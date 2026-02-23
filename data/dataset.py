"""PyTorch Dataset for language-model training."""

from __future__ import annotations

import torch
from torch.utils.data import Dataset


class LMDataset(Dataset):
    """Non-overlapping (x, y) chunks from a flat token-ID tensor.

    x = tokens[i   : i + block_size]
    y = tokens[i+1 : i + block_size + 1]
    """

    def __init__(self, token_ids: torch.Tensor, block_size: int):
        self.token_ids = token_ids
        self.block_size = block_size

    def __len__(self) -> int:
        return (len(self.token_ids) - 1) // self.block_size

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.block_size
        x = self.token_ids[start : start + self.block_size]
        y = self.token_ids[start + 1 : start + self.block_size + 1]
        return x, y
