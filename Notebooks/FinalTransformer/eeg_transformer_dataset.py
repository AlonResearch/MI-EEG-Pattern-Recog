from __future__ import annotations

import random

import torch
from torch.utils.data import Dataset


class EEGDataset(Dataset):
    """EEG Dataset for Motor Imagery Classification."""

    def __init__(self, X, y, augment: bool = False):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
        self.augment = augment

    def __len__(self) -> int:  # noqa: D401
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx]
        y = self.y[idx]

        if self.augment:
            if random.random() > 0.5:
                x = x + torch.randn_like(x) * 0.1
            if random.random() > 0.5:
                shift = random.randint(-10, 10)
                x = torch.roll(x, shift, dims=-1)

        return x, y

