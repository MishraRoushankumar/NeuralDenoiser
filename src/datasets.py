"""Paired image patches stored as train/val noisy and clean folders."""

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class PairedPatchDataset(Dataset):
    def __init__(self, root, split, augment=False):
        self.root = Path(root)
        self.split = split
        self.augment = augment
        noisy_dir = self.root / split / "noisy"
        clean_dir = self.root / split / "clean"
        self.noisy_files = sorted(noisy_dir.glob("*.png"))
        self.clean_files = [clean_dir / path.name for path in self.noisy_files]
        missing = [path for path in self.clean_files if not path.is_file()]
        if not self.noisy_files or missing:
            raise FileNotFoundError(
                f"Expected matching noisy/clean PNG patches in {noisy_dir} and {clean_dir}; "
                f"found {len(self.noisy_files)} noisy and {len(missing)} missing clean files"
            )

    def __len__(self):
        return len(self.noisy_files)

    @staticmethod
    def _tensor(path):
        array = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
        return torch.from_numpy(array).permute(2, 0, 1).contiguous()

    def __getitem__(self, index):
        noisy = self._tensor(self.noisy_files[index])
        clean = self._tensor(self.clean_files[index])
        if self.augment:
            if random.random() < 0.5:
                noisy, clean = noisy.flip(-1), clean.flip(-1)
            if random.random() < 0.5:
                noisy, clean = noisy.flip(-2), clean.flip(-2)
            turns = random.randrange(4)
            if turns:
                noisy, clean = (
                    torch.rot90(noisy, turns, (-2, -1)),
                    torch.rot90(clean, turns, (-2, -1)),
                )
        return noisy, clean
