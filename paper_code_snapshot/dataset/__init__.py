from pathlib import Path

from dataset.federated_dataset import FederatedDataset
from dataset.federated_dataset_dirichlet import FederatedDatasetDirichlet
from torchvision import transforms
from torchvision import datasets

maps = dict(dirichlet=FederatedDatasetDirichlet)


def _cifar_already_present(data_path, num_classes):
    root = Path(data_path)
    if num_classes == 10:
        return (root / "cifar-10-batches-py").is_dir()
    if num_classes == 100:
        return (root / "cifar-100-python").is_dir()
    return False


def _svhn_npz_present(data_path):
    root = Path(data_path)
    return (root / "train.npz").is_file() and (root / "test.npz").is_file()


def _svhn_already_present(data_path):
    root = Path(data_path)
    if _svhn_npz_present(root):
        return True
    return (root / "train_32x32.mat").is_file() and (root / "test_32x32.mat").is_file()


def _fashion_already_present(data_path):
    root = Path(data_path)
    return (root / "FashionMNIST" / "raw").is_dir()


def _ensure_targets(dataset):
    """Dirichlet partition expects ``dataset.targets`` as a list-like of labels."""
    if hasattr(dataset, "targets"):
        return dataset
    if hasattr(dataset, "labels"):
        labels = dataset.labels
        try:
            dataset.targets = labels.tolist()
        except AttributeError:
            dataset.targets = list(labels)
        return dataset
    raise AttributeError(f"{type(dataset)} has neither targets nor labels")


def _load_svhn(data_path, transform_train, transform_test):
    """
    Prefer ``train.npz``/``test.npz`` (no scipy). Fall back to torchvision+scipy for .mat.
    """
    from dataset.svhn_numpy import SVHNNumpy

    if _svhn_npz_present(data_path):
        train_dataset = SVHNNumpy(data_path, split="train", transform=transform_train)
        test_dataset = SVHNNumpy(data_path, split="test", transform=transform_test)
        return train_dataset, test_dataset

    try:
        import scipy  # noqa: F401
    except ImportError as e:
        raise RuntimeError(
            "SVHN .mat needs scipy, but this env has no network to pip-install it.\n"
            "On a PC with scipy, convert then SFTP the npz files:\n"
            "  python scripts/convert_svhn_mat_to_npz.py --src ./data/svhn --dst ./data/svhn\n"
            "Upload: data/svhn/train.npz  data/svhn/test.npz"
        ) from e

    download = not _svhn_already_present(data_path)
    train_dataset = datasets.SVHN(
        data_path, split="train", download=download, transform=transform_train
    )
    test_dataset = datasets.SVHN(
        data_path, split="test", download=download, transform=transform_test
    )
    _ensure_targets(train_dataset)
    _ensure_targets(test_dataset)
    return train_dataset, test_dataset


def get_dataset(data_name, data_path, num_classes):
    """
    Get dataset according to data name and data path.
    Prefer local files; only download when missing.
    """
    name = data_name.lower()
    transform_train, transform_test = data_transform(name)
    try:
        if name == "cifar":
            local_ok = _cifar_already_present(data_path, num_classes)
            download = not local_ok
            if num_classes == 10:
                train_dataset = datasets.CIFAR10(
                    data_path, train=True, download=download, transform=transform_train
                )
                test_dataset = datasets.CIFAR10(
                    data_path, train=False, download=download, transform=transform_test
                )
            elif num_classes == 100:
                train_dataset = datasets.CIFAR100(
                    data_path, train=True, download=download, transform=transform_train
                )
                test_dataset = datasets.CIFAR100(
                    data_path, train=False, download=download, transform=transform_test
                )
            else:
                raise NotImplementedError(f"No considering num_classes={num_classes}")
        elif name == "svhn":
            if num_classes != 10:
                raise NotImplementedError("SVHN only supports num_classes=10")
            train_dataset, test_dataset = _load_svhn(
                data_path, transform_train, transform_test
            )
        elif name in ("fashionmnist", "fashion_mnist", "fmnist"):
            if num_classes != 10:
                raise NotImplementedError("Fashion-MNIST only supports num_classes=10")
            download = not _fashion_already_present(data_path)
            train_dataset = datasets.FashionMNIST(
                data_path, train=True, download=download, transform=transform_train
            )
            test_dataset = datasets.FashionMNIST(
                data_path, train=False, download=download, transform=transform_test
            )
        else:
            raise NotImplementedError(f"No considering {data_name}")
    except Exception as e:
        if isinstance(e, RuntimeError) and "SVHN .mat needs scipy" in str(e):
            raise
        hint = (
            f"\n[{data_name}] Cannot load/download dataset under '{data_path}'.\n"
            "If the GPU server has no internet/DNS, download on a PC and SFTP to data/.\n"
            "CIFAR-100: https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz\n"
            "SVHN: upload train.npz + test.npz (preferred), or train/test_32x32.mat\n"
            "Fashion-MNIST: torchvision FashionMNIST under data/fashionmnist/\n"
        )
        raise RuntimeError(hint) from e
    return train_dataset, test_dataset


def build_dataset(**kwargs):
    train_dataset, test_dataset = get_dataset(
        kwargs["data_name"], kwargs["data_path"], kwargs["num_classes"]
    )
    train_fd = maps[kwargs["partition_type"]](dataset=train_dataset, **kwargs)
    kwargs["server_ratio"] = 0  # Do not split test set.
    test_fd = maps[kwargs["partition_type"]](dataset=test_dataset, **kwargs)
    return train_fd, test_fd


def data_transform(data_name):
    name = data_name.lower()
    if name == "cifar":
        transform_train = transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(
                    (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
                ),
            ]
        )
        transform_test = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(
                    (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
                ),
            ]
        )
        return transform_train, transform_test
    if name == "svhn":
        # SVHN is already 32x32 RGB; no horizontal flip (digits).
        transform_train = transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.ToTensor(),
                transforms.Normalize(
                    (0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970)
                ),
            ]
        )
        transform_test = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(
                    (0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970)
                ),
            ]
        )
        return transform_train, transform_test
    if name in ("fashionmnist", "fashion_mnist", "fmnist"):
        # 28x28 grayscale -> 32x32 RGB so ResNet-20 / CBFL generators stay 3-channel.
        transform_train = transforms.Compose(
            [
                transforms.Resize(32),
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.Grayscale(num_output_channels=3),
                transforms.ToTensor(),
                transforms.Normalize((0.2860, 0.2860, 0.2860), (0.3530, 0.3530, 0.3530)),
            ]
        )
        transform_test = transforms.Compose(
            [
                transforms.Resize(32),
                transforms.Grayscale(num_output_channels=3),
                transforms.ToTensor(),
                transforms.Normalize((0.2860, 0.2860, 0.2860), (0.3530, 0.3530, 0.3530)),
            ]
        )
        return transform_train, transform_test
    raise NotImplementedError(f"No considering {data_name}")
