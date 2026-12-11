"""SVHN loader from .npz (no scipy required on GPU servers)."""
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset


class SVHNNumpy(Dataset):
    """
    Load SVHN from ``{root}/train.npz`` or ``{root}/test.npz``.

    Arrays are produced by ``scripts/convert_svhn_mat_to_npz.py``:
      X: uint8 (N, 32, 32, 3), y: int64 (N,) with label 0 for digit zero.
    """

    def __init__(self, root, split="train", transform=None):
        root = Path(root)
        path = root / f"{split}.npz"
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Convert .mat on a PC with scipy:\n"
                f"  python scripts/convert_svhn_mat_to_npz.py --src <mat_dir> --dst {root}"
            )
        data = np.load(path)
        self.data = data["X"]
        self.labels = data["y"].astype(np.int64).reshape(-1)
        self.targets = self.labels.tolist()
        # CBFL / FederatedDataset use len(dataset.classes) as C
        self.classes = [str(i) for i in range(10)]
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        img = Image.fromarray(self.data[index])
        target = int(self.labels[index])
        if self.transform is not None:
            img = self.transform(img)
        return img, target
