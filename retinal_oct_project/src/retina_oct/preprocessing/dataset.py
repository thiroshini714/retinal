"""PyTorch Dataset over the resized image cache, plus DataLoader and class-weight helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .transforms import build_transforms


class OCTCacheDataset(Dataset):
    """Reads (H, W) uint8 images from the .npy cache by manifest row. The memmap is opened lazily in
    each DataLoader worker (memmaps must not be shared across processes)."""

    def __init__(self, cache_path: str, rows: np.ndarray, labels: np.ndarray, transform):
        if len(rows) != len(labels):
            raise ValueError("rows and labels must have the same length")
        self.cache_path = str(cache_path)
        self.rows = np.asarray(rows, dtype=np.int64)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.transform = transform
        self._cache = None

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        if self._cache is None:
            self._cache = np.load(self.cache_path, mmap_mode="r")
        image = np.array(self._cache[self.rows[index]])  # copy out of the memmap
        return self.transform(image), int(self.labels[index]), int(self.rows[index])


def select_rows(frame: pd.DataFrame, split: str, data: str = "full_train") -> pd.DataFrame:
    """Rows for a split. ``data='tuning_subset'`` restricts *training* rows to the tuning subset."""
    part = frame[frame["split"] == split]
    if split == "train" and data == "tuning_subset":
        part = part[part["in_tuning_subset"].astype(bool)]
    elif data not in ("full_train", "tuning_subset"):
        raise ValueError(f"Unknown data selection {data!r}")
    return part


def class_weights(labels: np.ndarray, num_classes: int) -> torch.Tensor:
    """Inverse-frequency weights normalised to mean 1 (legitimate imbalance handling, no duplication)."""
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    if (counts == 0).any():
        raise ValueError(f"Some classes have no training samples: {counts.tolist()}")
    weights = counts.sum() / (num_classes * counts)
    return torch.tensor(weights / weights.mean(), dtype=torch.float32)


def make_loader(cache_path, frame_part: pd.DataFrame, in_channels: int, train_stats, aug, train: bool,
                batch_size: int, num_workers: int, weighted_sampler: bool = False, seed: int = 0) -> DataLoader:
    dataset = OCTCacheDataset(cache_path, frame_part["row"].to_numpy(), frame_part["label_idx"].to_numpy(),
                              build_transforms(in_channels, train_stats, aug, train))
    sampler = None
    if train and weighted_sampler:
        w = class_weights(dataset.labels, int(dataset.labels.max()) + 1).numpy()[dataset.labels]
        sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), len(w),
                                        generator=torch.Generator().manual_seed(seed))
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=train and sampler is None, sampler=sampler,
        num_workers=num_workers, pin_memory=torch.cuda.is_available(), drop_last=False,
        persistent_workers=num_workers > 0, generator=torch.Generator().manual_seed(seed) if train else None,
    )


def describe_loader_data(frame_part: pd.DataFrame) -> dict[str, Any]:
    return {"images": int(len(frame_part)),
            "class_counts": {k: int(v) for k, v in frame_part["label"].value_counts().sort_index().items()}}
