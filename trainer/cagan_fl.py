"""
论文方法实现

主方法：全局元生成器 + 拷贝即用 + 本地 CE+KD，仅聚合分类器。
入口：main.py 读 yaml，aggregation_type=cagan → 本类 CAGANFL。

论文主方法配置（不微调 G、论文推荐）：
  configs/cifar/cagan_c10_ablate_no_gft.yaml   generator_finetune_steps: 0
完整变体（消融：本地微调 G）：
  configs/cifar/cagan_c10.yaml                 generator_finetune_steps: 5

对应论文：方法节 / 算法伪代码 Algorithm 1。
"""
import copy
import random
from collections import OrderedDict

import numpy as np
import torch
import torch.distributed as tdist
import torch.nn as nn

from models.generator import Conditional_Generator
from trainer.federated_averaging import FederatedAveraging
from torchutils.distributed import is_master, rank, world_size
from torchutils.metrics import _all_reduce
from utils.lr_scheduler import StepLR
from utils.loss_function import AT, loss_cross_entropy, loss_kd
from utils.utils import (
    AverageMeter,
    ModelHook,
    TimeRecorder,
    partition,
    save_checkpoint,
    st_all_reduce,
    st_broadcast,
    st_copy,
)


def _inverse_class_weights(dataset_train, client_id, num_classes, eps=1e-8):
    """
    论文：逆频率权重 w_{k,c}（衡量客户端 k 上类别 c 有多稀缺）。

        P_{k,c} = n_{k,c} / n_k
        w_{k,c} = (P_{k,c}+ε)^{-1} / Σ_j (P_{k,j}+ε)^{-1}

    实现用 Laplace 平滑：(counts+1)/(sum+C)，空类也能分到非零权重。
    w 越大 → 后面合成样本越优先补这一类。
    """
    targets = dataset_train.dataset.targets
    idxs = dataset_train.indices[client_id]
    counts = np.zeros(num_classes, dtype=np.float64)
    for idx in idxs:
        counts[int(targets[idx])] += 1.0
    # P_{k,c} 的平滑估计
    p = (counts + 1.0) / (counts.sum() + num_classes)
    inv = 1.0 / (p + eps)
    w = inv / inv.sum()
    return w.astype(np.float64)


class CAGANFL(FederatedAveraging):
    """
    论文框架中的服务器+客户端训练循环。
    服务器维护：全局分类器 F_global（继承的 self.global_model）和元生成器 G_meta。
    客户端维护：本地分类器 F_k（self.local_model）和拷贝来的 G_k（self.local_generator）。
    """

    def __init__(self, params):
        super().__init__(params)
        self.img_size = params.get("img_size", 32)
        self.img_channels = params.get("img_channels", 3)
        self.latent_dim = params.get("latent_dim", 100)  # 噪声 z 的维度
        self.lr_G = params.get("lr_G", 0.001)
        self.gen_batch_size = params.get("gen_batch_size", 256)
        self.fake_batch_size = params.get("fake_batch_size", 50)  # 论文 B_fake，合成批大小
        # T_warm：t < warmup 只做 FedAvg；t >= warmup 才开生成增强（实验取 700）
        self.warmup_round = params.get("warmup_round", 50)
        self.gen_interval = params.get("gen_interval", 1)
        # 论文主方法 = 0（拷贝即用）；完整变体 = 5（本地微调 G_k）
        self.generator_finetune_steps = params.get("generator_finetune_steps", 5)
        # T_meta：服务器一次性预对齐步数（实验取 1000）
        self.meta_pretrain_iterations = params.get(
            "meta_pretrain_iterations", 0
        )
        self.BNS_w = params.get("BNS_w", 10)  # λ_BNS
        self.gen_CE_w = params.get("gen_CE_w", 1)  # λ_CE（生成器预对齐）
        self.temperature = params.get("temperature", 5)  # KD 温度 T
        self.alpha_kd = params.get("alpha_kd", 1.0)  # α_KD；消融无KD时设 0
        self.cagan_use_at = params.get("cagan_use_at", False)  # 论文主方法不用 AT
        self.alpha_fake = params.get("alpha_fake", 1.0)
        self.AT_w = params.get("AT_w", 400)
        # True=完整变体还聚合生成器；论文主方法可不聚合（消融 no_gagg）
        self.aggregate_generator = params.get("aggregate_generator", True)
        # False=均匀类权重消融
        self.use_inverse_class_weights = params.get(
            "use_inverse_class_weights", True
        )

        self.mean_list = []
        self.var_list = []
        self.teacher_running_mean = []
        self.teacher_running_var = []

        # G_meta：服务器元生成器，论文图中虚线通道下发的 φ
        self.meta_generator = Conditional_Generator(
            self.num_classes, self.latent_dim, self.img_size, self.img_channels
        ).to(self.device)
        self.optimizer_G_meta = torch.optim.Adam(
            self.meta_generator.parameters(), lr=self.lr_G, betas=(0.5, 0.999)
        )

        # G_k：客户端拷贝；主方法只用来采样，不回传
        self.local_generator = Conditional_Generator(
            self.num_classes, self.latent_dim, self.img_size, self.img_channels
        ).to(self.device)

        # 教师 F_tea：上一轮全局模型快照，本地训练时冻结
        self.pre_global_model = copy.deepcopy(self.global_model)
        # 本地分类器 F_k
        self.local_model = copy.deepcopy(self.global_model)
        self.hook_global = None
        self.hook_local = None

        if self.use_inverse_class_weights:
            self.client_class_weights = [
                _inverse_class_weights(
                    self.dataset["train"], k, self.num_classes
                )
                for k in range(self.num_clients)
            ]
        else:
            # 消融：均匀类权重，不再按缺类程度采样
            self.client_class_weights = [
                np.ones(self.num_classes, dtype=np.float64) / self.num_classes
                for _ in range(self.num_clients)
            ]
        self._meta_server_warmed = False

    def hook_fn_forward(self, module, input, output):
        """挂在教师 BN 层：记录合成图的批均值/方差，以及教师 running 统计，供 L_BNS。"""
        inp = input[0]
        mean = inp.mean([0, 2, 3])
        var = inp.var([0, 2, 3], unbiased=False)
        self.mean_list.append(mean)
        self.var_list.append(var)
        self.teacher_running_mean.append(module.running_mean)
        self.teacher_running_var.append(module.running_var)

    def _bns_loss(self):
        """
        论文预对齐第二项 L_BNS（BN 统计匹配）：
            (1/L) Σ_l [ log(σ_tea / σ) + (σ^2 + (μ-μ_tea)^2)/(2 σ_tea^2) - 1/2 ]
        让合成样本在教师网络里的中间层分布接近真实数据。
        """
        eps = 1e-6
        if len(self.mean_list) == 0:
            return torch.zeros(1, device=self.device)
        bns = torch.zeros(1, device=self.device)
        for num in range(len(self.mean_list)):
            bns += torch.sum(
                torch.log(
                    torch.sqrt(self.teacher_running_var[num])
                    / torch.sqrt(self.var_list[num] + eps)
                )
                + (self.var_list[num] + torch.pow(
                    self.mean_list[num] - self.teacher_running_mean[num], 2
                ))
                / (self.teacher_running_var[num] * 2 + eps)
                - 0.5
            )
        return bns / len(self.mean_list)

    def meta_server_pretrain(self, federated_round):
        """
        论文：服务器端一次性元生成器预对齐（首次进入生成增强时做，之后不再训 G_meta）。
            x̃ = G_meta(z, y; φ)，y 均匀采样
            L_CE^G = CE(F_global(x̃), y)
            L_G = λ_CE L_CE^G + λ_BNS L_BNS
        对齐完 φ 固定，各客户端只拷贝使用。
        """
        self.pre_global_model.eval()
        self.meta_generator.train()
        gen_bs = self.gen_batch_size
        for _ in range(self.meta_pretrain_iterations):
            self.mean_list.clear()
            self.var_list.clear()
            self.teacher_running_mean.clear()
            self.teacher_running_var.clear()

            z = torch.randn(gen_bs, self.latent_dim, device=self.device)
            labels = torch.randint(0, self.num_classes, (gen_bs,), device=self.device)
            gen_imgs = self.meta_generator(z, labels)  # x̃ = G(z,y)
            outputs_t = self.pre_global_model(gen_imgs, out_feature=False)
            ce_loss = nn.CrossEntropyLoss()(outputs_t, labels)  # L_CE^G
            bns_loss = self._bns_loss()  # L_BNS

            self.optimizer_G_meta.zero_grad()
            loss = self.gen_CE_w * ce_loss + self.BNS_w * bns_loss  # L_G
            loss.backward()
            self.optimizer_G_meta.step()

            self.mean_list.clear()
            self.var_list.clear()
            self.teacher_running_mean.clear()
            self.teacher_running_var.clear()
            self.hook_global.layer_outputs.clear()

        self.logger.info(
            f"[CAGAN] meta_server_pretrain done at round {federated_round}, "
            f"iters={self.meta_pretrain_iterations}"
        )

    def finetune_local_generator(self, local_gen, opt_g, class_weights_np):
        """
        完整变体才用：本地少步微调 G_k。
        论文主方法 generator_finetune_steps=0，本循环不执行，即「拷贝即用、不微调」。
        """
        class_w = torch.tensor(
            class_weights_np, dtype=torch.float32, device=self.device
        )
        local_gen.train()
        self.pre_global_model.eval()
        gen_bs = min(self.gen_batch_size, 256)

        for _ in range(self.generator_finetune_steps):
            self.mean_list.clear()
            self.var_list.clear()
            self.teacher_running_mean.clear()
            self.teacher_running_var.clear()

            labels = torch.multinomial(class_w, gen_bs, replacement=True).to(
                self.device
            )
            z = torch.randn(gen_bs, self.latent_dim, device=self.device)
            gen_imgs = local_gen(z, labels)
            outputs_t = self.pre_global_model(gen_imgs, out_feature=False)
            ce_loss = nn.CrossEntropyLoss()(outputs_t, labels)
            bns_loss = self._bns_loss()

            opt_g.zero_grad()
            loss = self.gen_CE_w * ce_loss + self.BNS_w * bns_loss
            loss.backward()
            opt_g.step()

            self.mean_list.clear()
            self.var_list.clear()
            self.teacher_running_mean.clear()
            self.teacher_running_var.clear()
            self.hook_global.layer_outputs.clear()

    def train_with_fake_and_kd(
        self, model, optimizer, data_loader, device, class_weights_np, local_gen
    ):
        """
        论文本地目标（生成增强阶段）：
            min_θk  E_{(x,y)~ D_k ∪ D̃_k} [ L_CE + α_KD L_KD ]
        G_k 只前向生成，eval + detach，不反传到生成器。
        """
        model.train()
        local_gen.eval()  # 生成器不训练
        self.pre_global_model.eval()  # 教师冻结
        total_ce = AverageMeter()
        total_kd = AverageMeter()
        total_at = AverageMeter()

        class_w = torch.tensor(
            class_weights_np, dtype=torch.float32, device=device
        )

        for _, (data, targets) in enumerate(data_loader):
            data = data.to(device)
            targets = targets.to(device)
            optimizer.zero_grad()

            # y_fake ~ Categorical(w_{k,1},...,w_{k,C})，缺类权重大、多补
            fake_labels = torch.multinomial(
                class_w, self.fake_batch_size, replacement=True
            ).to(device)
            z = torch.randn(self.fake_batch_size, self.latent_dim, device=device)
            gen_imgs = local_gen(z, fake_labels).detach()  # x̃ = G_k(z, y_fake)

            # 联合批次：真实 ∪ 合成
            total_input = torch.cat([data, gen_imgs], dim=0)
            total_targets = torch.cat([targets, fake_labels], dim=0)

            output = model(total_input)  # p = F_k(X)
            loss_ce = loss_cross_entropy(output, total_targets)  # L_CE

            with torch.no_grad():
                teacher_out = self.pre_global_model(
                    total_input, out_feature=False
                )  # q = F_tea(X)
            # L_KD = T^2 KL(softmax(q/T) || softmax(p/T))，见 utils/loss_function.py
            loss_kd_val = loss_kd(
                output, teacher_out, T=self.temperature
            )

            loss = loss_ce + self.alpha_kd * loss_kd_val  # L = L_CE + α_KD L_KD

            if self.cagan_use_at:
                global_layer_outputs = self.hook_global.get_layer_outputs()
                local_layer_outputs = self.hook_local.get_layer_outputs()
                loss_at = sum(
                    AT(p=2)(
                        local_layer_outputs[j],
                        global_layer_outputs[j].detach(),
                    )
                    for j in range(len(global_layer_outputs))
                )
                loss = loss + self.alpha_fake * loss_at * self.AT_w
                total_at.update(
                    float(loss_at)
                    if isinstance(loss_at, torch.Tensor)
                    else loss_at,
                    total_input.size(0),
                )

            loss.backward()
            optimizer.step()

            total_ce.update(loss_ce.item(), total_input.size(0))
            total_kd.update(loss_kd_val.item(), total_input.size(0))

            self.mean_list.clear()
            self.var_list.clear()
            self.teacher_running_mean.clear()
            self.teacher_running_var.clear()
            self.hook_global.layer_outputs.clear()
            self.hook_local.layer_outputs.clear()

        return total_ce, total_kd, total_at

    def run(self):
        """
        论文算法 1 主循环：for t = 1..T
          t < T_warm → 标准 FedAvg（只训分类器）
          t ≥ T_warm → 预对齐（仅一次）→ 拷贝 G → CE+KD → 只聚合 θ
        """
        self.logger.info("federated training (CAGAN-FL)...")
        time_recoder = TimeRecorder(
            self.start_round, self.total_round, self.logger
        )
        lr_scheduler = StepLR(
            self.lr, self.params["lr_decay"], self.params["lr_decay_interval"]
        )

        best_round = -1
        best_acc = 0.0

        for m in self.pre_global_model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.register_forward_hook(self.hook_fn_forward)

        self.hook_global = ModelHook(
            self.pre_global_model, self.model_name, self.num_classes
        )
        self.hook_local = ModelHook(
            self.local_model, self.model_name, self.num_classes
        )

        global_weight = None
        gen_global_weight = None

        for federated_round in range(self.start_round, self.total_round + 1):
            st_broadcast(self.global_model.state_dict())  # 下发 θ^t

            self.client_selection()  # 采样客户端子集 S_t
            assert len(self.selected_clients) > 0
            clients_weight = self.get_clients_weight()  # n_k / Σ n_j

            # 是否进入生成增强阶段（论文 T_warm=700）
            use_gen = federated_round >= self.warmup_round and (
                (federated_round - self.warmup_round) % self.gen_interval == 0
            )

            # 教师 ← 当前全局模型（本轮本地训练期间冻结）
            st_copy(
                src=self.global_model.state_dict(),
                dst=self.pre_global_model.state_dict(),
            )

            # 首次启用生成器时做一次预对齐，之后 _meta_server_warmed=True 不再训 G_meta
            if (
                use_gen
                and self.meta_pretrain_iterations > 0
                and not self._meta_server_warmed
            ):
                self.meta_server_pretrain(federated_round)
                self._meta_server_warmed = True

            if global_weight is None:
                global_weight = OrderedDict()
                for name, data in self.global_model.state_dict().items():
                    if "num_batches_tracked" in name:
                        continue
                    global_weight[name] = torch.zeros_like(data)
            else:
                for data in global_weight.values():
                    data.data.zero_()

            if use_gen and self.aggregate_generator:
                if gen_global_weight is None:
                    gen_global_weight = OrderedDict()
                    for name, data in self.meta_generator.state_dict().items():
                        if "num_batches_tracked" in name:
                            continue
                        gen_global_weight[name] = torch.zeros_like(data)
                else:
                    for data in gen_global_weight.values():
                        data.data.zero_()

            total_loss_ce, total_loss_kd, total_loss_at = 0.0, 0.0, 0.0

            n_clients = len(self.selected_clients)
            task_ids = partition(list(range(n_clients)), world_size())
            client_ids = [
                self.selected_clients[task_id] for task_id in task_ids[rank()]
            ]

            for _, client_id in zip(task_ids[rank()], client_ids):
                # θ_k ← θ^t
                st_copy(
                    src=self.global_model.state_dict(),
                    dst=self.local_model.state_dict(),
                )
                optimizer = torch.optim.SGD(
                    self.local_model.parameters(),
                    lr=self.lr,
                    momentum=self.momentum,
                    weight_decay=self.weight_decay,
                )
                data_iterator = self.client_train_loader[client_id]
                cw = self.client_class_weights[client_id]

                for internal_epoch in range(1, self.local_round + 1):  # 本地 E 个 epoch
                    if use_gen:
                        if internal_epoch == 1:
                            # G_k := G_meta  拷贝即用（论文主方法到此为止）
                            st_copy(
                                src=self.meta_generator.state_dict(),
                                dst=self.local_generator.state_dict(),
                            )
                            opt_g = torch.optim.Adam(
                                self.local_generator.parameters(),
                                lr=self.lr_G,
                                betas=(0.5, 0.999),
                            )
                            self.finetune_local_generator(
                                self.local_generator,
                                opt_g,
                                cw,
                            )
                        ce_m, kd_m, at_m = self.train_with_fake_and_kd(
                            self.local_model,
                            optimizer,
                            data_iterator,
                            self.device,
                            cw,
                            self.local_generator,
                        )
                        w = clients_weight[client_id]
                        if isinstance(w, torch.Tensor):
                            w = float(w.item())
                        total_loss_ce += ce_m.avg * w
                        total_loss_kd += kd_m.avg * w
                        total_loss_at += at_m.avg * w
                    else:
                        # 预热阶段：只用真实数据做 CE，等价 FedAvg 本地更新
                        obj = self.local_train(
                            self.local_model,
                            optimizer,
                            data_iterator,
                            self.device,
                            client_id,
                        )
                        w = clients_weight[client_id]
                        if isinstance(w, torch.Tensor):
                            w = float(w.item())
                        total_loss_ce += obj.avg * w

                # 单通道聚合分类器：θ^{t+1} = Σ (n_k / Σ n_j) θ_k
                local_state_dict = self.local_model.state_dict()
                for name in global_weight.keys():
                    global_weight[name].add_(
                        local_state_dict[name] * clients_weight[client_id]
                    )

                # 完整变体才把 φ_k 加权进元生成器；论文主方法可不走这里
                if (
                    use_gen
                    and self.aggregate_generator
                    and gen_global_weight is not None
                ):
                    local_sd = self.local_generator.state_dict()
                    for name in gen_global_weight.keys():
                        gen_global_weight[name].add_(
                            local_sd[name] * clients_weight[client_id]
                        )

            if tdist.is_available() and tdist.is_initialized():
                tdist.barrier()

            st_all_reduce(global_weight)
            st_copy(src=global_weight, dst=self.global_model.state_dict())  # 更新 F_global

            if (
                use_gen
                and self.aggregate_generator
                and gen_global_weight is not None
            ):
                st_all_reduce(gen_global_weight)
                st_copy(
                    src=gen_global_weight,
                    dst=self.meta_generator.state_dict(),
                )

            total_loss_ce, total_loss_kd, total_loss_at = _all_reduce(
                total_loss_ce, total_loss_kd, total_loss_at
            )
            self.logger.info(
                f"Epoch: {federated_round}, loss_ce: {total_loss_ce}, "
                f"loss_kd: {total_loss_kd}, loss_at: {total_loss_at}"
            )

            round_loss, round_acc = self.distributed_evaluation(
                self.global_model, self.dataset["test"].dataset, self.device
            )

            self.writer.add_scalar("test/round_loss", round_loss, federated_round)
            self.writer.add_scalar(
                "test/round_acc", round_acc / 100.0, federated_round
            )

            self.lr = lr_scheduler.update(federated_round)

            state_dict = {
                "state_dict": self.global_model.state_dict(),
                "meta_generator": self.meta_generator.state_dict(),
                "optimizer_G_meta": self.optimizer_G_meta.state_dict(),
                "round": federated_round,
                "lr": self.lr,
            }
            if is_master():
                if round_acc > best_acc:
                    best_acc, best_round = round_acc, federated_round
                    save_checkpoint(state_dict, True, self.save_folder)
                else:
                    save_checkpoint(state_dict, False, self.save_folder)
                if federated_round % self.save_interval == 0:
                    ckpt = (
                        f"{self.save_folder}/checkpoint_{federated_round}.pth.tar"
                    )
                    torch.save(state_dict, ckpt)

            time_recoder.update()
            self.logger.info(
                f"Round {federated_round}, lr:{self.lr}, acc:{round_acc:.2f}%, "
                f"@Best:({best_acc:.2f}%, {best_round})"
                f"{self.participation_log_suffix()}"
            )

    def client_selection(self):
        """采样 S_t；支持 Work-A 过采样与邀请后掉线仿真。"""
        self.participation_client_selection()

    def get_clients_weight(self):
        """FedAvg / FedPAR 权重（幸存者上归一化）。"""
        return self.participation_clients_weight()

    def local_train(self, model, optimizer, data_loader, device, client):
        """预热阶段本地 CE，对应算法：t < T_warm 时在 D_k 上训练。"""
        model.train()
        obj = AverageMeter()
        for _, (data, targets) in enumerate(data_loader):
            data = data.to(device)
            targets = targets.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = loss_cross_entropy(output, targets)
            loss.backward()
            optimizer.step()
            obj.update(loss.item(), data.size(0))
            self.hook_local.layer_outputs.clear()
        return obj
