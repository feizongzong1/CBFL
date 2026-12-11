# Frozen Meta-Generator FL — Minimal Reproducible Snapshot

Paper code snapshot (runnable core only). **Not** the full lab workspace (no `exp_output/`, wheels, patents, or third-party FedVLS/FedLF/FedLoGe trees).

> **Stable Synthetic Supervision Matters More Than Generator Personalization: A Frozen Meta-Generator for Class-Imbalanced Federated Learning**

## What this snapshot includes

| Path | Role |
|------|------|
| `main.py` | Entry |
| `trainer/` | FedAvg / FedProx / SCAFFOLD / FedNova / CAGAN-FL (frozen meta-G) |
| `models/` | ResNet-20 + conditional generator |
| `dataset/` `utils/` `torchutils/` | Data & helpers |
| `configs/` | Paper main / ablation / baseline YAMLs only |

**Proposed method config:** `configs/cifar/cagan_c10_ablate_no_gft.yaml`  
(`generator_finetune_steps: 0` → freeze after one-shot server pre-align)

## Setup

```bash
pip install -r requirements.txt
```

Default `data_path` is `./data` (auto-download CIFAR-10 / Fashion-MNIST / SVHN on first run).

## Reproduce paper main run (CIFAR-10, α=0.1, seed 7777)

```bash
export CUDA_VISIBLE_DEVICES=0
# some servers need:
# export LD_LIBRARY_PATH=$PWD/.venv/lib/python3.10/site-packages/nvidia/nvjitlink/lib:$PWD/.venv/lib/python3.10/site-packages/nvidia/cusparse/lib:$LD_LIBRARY_PATH

python -u main.py \
  --params ./configs/cifar/cagan_c10_ablate_no_gft.yaml \
  --name cagan_proposed \
  --seed 7777 \
  -o exp_output/cagan_c10_proposed_s7777
```

Or:

```bash
bash scripts/run_paper_core.sh
```

Expected protocol: \(K=100\), 10% clients/round, \(T=1000\), \(T_{\mathrm{warm}}=700\), ResNet-20. Report **Best** and **Last-100 Mean** from `log.txt`.

## Other paper configs

| Setting | YAML |
|---------|------|
| Proposed CIFAR-10 | `configs/cifar/cagan_c10_ablate_no_gft.yaml` |
| Full variant (local G FT + agg) | `configs/cifar/cagan_c10.yaml` |
| FT w/o G aggregation | `configs/cifar/cagan_c10_ablate_no_gagg.yaml` |
| w/o KD | `configs/cifar/cagan_c10_ablate_no_kd.yaml` |
| Uniform class weights | `configs/cifar/cagan_c10_ablate_uniform_w.yaml` |
| α=0.05 | `configs/cifar/cagan_c10_a005.yaml` |
| Fashion-MNIST / SVHN Proposed | `configs/fashionmnist/cagan_fmnist.yaml`, `configs/svhn/cagan_svhn.yaml` |
| Opt. baselines | `fedavg_*`, `fedprox_*`, `scaffold_*`, `fednova_*` |

FedVLS / FedLF / FedLoGe were run from separate `third_party/` checkouts under matched federation protocol; they are **not** bundled here.

## GitHub upload

Push **this folder** as the public repo root (not the entire `CBFL-main` lab tree):

```bash
cd paper_code_snapshot
git init
git add .
git commit -m "Minimal reproducible code for frozen meta-generator FL"
git branch -M main
git remote add origin https://github.com/feizongzong1/CBFL.git
git push -u origin main
```

## Citation

Please cite the paper when using this code.
