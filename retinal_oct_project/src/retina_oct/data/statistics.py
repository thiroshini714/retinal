"""Dataset statistics, computed only from the manifest built from the real records."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .integrity import duplicate_summary


def _counts(series: pd.Series, order: list[str] | None = None) -> dict[str, int]:
    counts = series.value_counts()
    if order:
        counts = counts.reindex(order, fill_value=0)
    return {str(k): int(v) for k, v in counts.items()}


def dataset_statistics(manifest: pd.DataFrame, class_names: list[str]) -> dict[str, Any]:
    readable = manifest[manifest["readable"].astype(bool)]
    total = len(manifest)
    class_counts = _counts(manifest["label"], class_names)
    stats: dict[str, Any] = {
        "total_records": total,
        "readable_images": int(len(readable)),
        "unreadable_images": int(total - len(readable)),
        "unreadable_errors": _counts(manifest.loc[~manifest["readable"].astype(bool), "error"].fillna("unknown")),
        "class_counts": class_counts,
        "class_percent": {k: (100.0 * v / total if total else 0.0) for k, v in class_counts.items()},
        "original_split_counts": _counts(manifest["original_split"]),
        "class_by_original_split": {
            split: _counts(group["label"], class_names) for split, group in manifest.groupby("original_split")
        },
        "class_percent_by_original_split": {
            split: {k: float(v) for k, v in (group["label"].value_counts(normalize=True).reindex(class_names, fill_value=0) * 100).items()}
            for split, group in manifest.groupby("original_split")
        },
        "format_counts": _counts(readable["format"].fillna("unknown")),
        "mode_counts": _counts(readable["mode"].fillna("unknown")),
        "dimension_counts_top20": {
            f"{int(w)}x{int(h)}": int(n)
            for (w, h), n in readable.groupby(["width", "height"]).size().sort_values(ascending=False).head(20).items()
        },
        "distinct_dimensions": int(readable.groupby(["width", "height"]).ngroups),
        "width_summary": {k: float(v) for k, v in readable["width"].describe().items()},
        "height_summary": {k: float(v) for k, v in readable["height"].describe().items()},
        "file_size_bytes_summary": {k: float(v) for k, v in readable["num_bytes"].describe().items()},
        "duplicates_by_file_bytes": duplicate_summary(manifest, "md5"),
        "duplicates_by_decoded_pixels": duplicate_summary(manifest, "pixel_md5"),
    }
    return stats


def pixel_mean_std(cache: np.ndarray, rows: np.ndarray, chunk: int = 2048) -> dict[str, float]:
    """Mean/std of [0,1]-scaled pixels over the given rows (training split only - no test leakage)."""
    total, total_sq, count = 0.0, 0.0, 0
    for start in range(0, len(rows), chunk):
        block = cache[np.sort(rows[start:start + chunk])].astype(np.float64) / 255.0
        total += block.sum()
        total_sq += np.square(block).sum()
        count += block.size
    mean = total / count
    std = float(np.sqrt(max(total_sq / count - mean ** 2, 0.0)))
    return {"mean": float(mean), "std": std, "num_images": int(len(rows))}
