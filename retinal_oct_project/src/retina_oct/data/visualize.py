"""Dataset visualisations. Every image shown is loaded from the real dataset by its row index."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from PIL import Image

from ..plotting import CLASS_COLORS, SPLIT_COLORS, TEXT, plt, save


def original_image_getter(dataset, image_column: str) -> Callable[[int], Image.Image]:
    """Return ``row -> PIL image`` reading the original bytes from the (decode=False) HF dataset."""
    def get(row: int) -> Image.Image:
        item = dataset[int(row)][image_column]
        if isinstance(item, Image.Image):
            return item
        return Image.open(io.BytesIO(item["bytes"]))
    return get


def sample_grid(manifest: pd.DataFrame, get_image, label: str, out: Path, n: int = 8, seed: int = 0) -> Path:
    pool = manifest[(manifest["label"] == label) & manifest["readable"].astype(bool)]
    chosen = pool.sample(n=min(n, len(pool)), random_state=seed)
    cols = 4
    rows = int(np.ceil(len(chosen) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.6 * rows))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, (_, rec) in zip(np.atleast_1d(axes).ravel(), chosen.iterrows()):
        img = get_image(rec["row"])
        ax.imshow(img.convert("L"), cmap="gray")
        ax.set_title(f"{rec['original_split']} | {img.width}x{img.height}", fontsize=8, color=TEXT)
    fig.suptitle(f"{label} - real OCT2017 samples (random, seed={seed})", fontweight="bold")
    return save(fig, out)


def class_distribution(stats: dict[str, Any], out_dir: Path) -> list[Path]:
    names = list(stats["class_counts"].keys())
    counts = [stats["class_counts"][k] for k in names]
    perc = [stats["class_percent"][k] for k in names]
    colors = [CLASS_COLORS.get(k, "#257de0") for k in names]
    paths = []

    fig, ax = plt.subplots(figsize=(6.5, 4))
    bars = ax.bar(names, counts, color=colors, width=0.6)
    ax.bar_label(bars, labels=[f"{c:,}" for c in counts], padding=3, fontsize=9)
    ax.set_ylabel("Images")
    ax.set_title("Images per class (all records)")
    paths.append(save(fig, out_dir / "class_distribution_counts.png"))

    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    bars = ax.barh(names[::-1], perc[::-1], color=colors[::-1], height=0.6)
    ax.bar_label(bars, labels=[f"{p:.1f}%" for p in perc[::-1]], padding=3, fontsize=9)
    ax.set_xlabel("Share of all records (%)")
    ax.set_title("Class distribution (%)")
    paths.append(save(fig, out_dir / "class_distribution_percent.png"))
    return paths


def split_distribution(table: dict[str, dict[str, int]], title: str, out: Path) -> Path:
    """Grouped bars: classes on the x-axis, one bar per split. ``table`` = {split: {class: n}}."""
    splits = list(table.keys())
    classes = sorted({c for v in table.values() for c in v})
    x = np.arange(len(classes))
    width = 0.8 / max(len(splits), 1)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for i, split in enumerate(splits):
        vals = [table[split].get(c, 0) for c in classes]
        bars = ax.bar(x + (i - (len(splits) - 1) / 2) * width, vals, width * 0.92,
                      label=split, color=SPLIT_COLORS.get(split, "#6a4ce2"))
        ax.bar_label(bars, labels=[f"{v:,}" for v in vals], padding=2, fontsize=7)
    ax.set_xticks(x, classes)
    ax.set_ylabel("Images")
    ax.set_yscale("log")
    ax.set_title(title + " (log scale)")
    ax.legend()
    return save(fig, out)


def dimension_analysis(manifest: pd.DataFrame, out: Path) -> Path:
    readable = manifest[manifest["readable"].astype(bool)]
    grouped = readable.groupby(["width", "height"]).size().reset_index(name="n")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.scatter(grouped["width"], grouped["height"], s=np.clip(grouped["n"] / grouped["n"].max() * 600, 12, 600),
                color="#257de0", alpha=0.6, edgecolor="white", linewidth=1.5)
    for _, r in grouped.nlargest(5, "n").iterrows():
        ax1.annotate(f"{int(r.width)}x{int(r.height)}\n{int(r.n):,}", (r.width, r.height), fontsize=7,
                     xytext=(6, 6), textcoords="offset points")
    ax1.set_xlabel("Width (px)")
    ax1.set_ylabel("Height (px)")
    ax1.set_title("Original image dimensions (bubble = count)")
    aspect = readable["width"] / readable["height"]
    ax2.hist(aspect, bins=40, color="#257de0", edgecolor="white")
    ax2.set_xlabel("Aspect ratio (width / height)")
    ax2.set_ylabel("Images")
    ax2.set_title("Aspect ratio distribution")
    return save(fig, out)


def preprocessing_preview(get_image, cache: np.ndarray, rows: list[int], labels: list[str], out: Path) -> Path:
    """Original image next to its cached, resized grayscale version (verifies the cache visually)."""
    fig, axes = plt.subplots(len(rows), 2, figsize=(7, 2.4 * len(rows)))
    axes = np.atleast_2d(axes)
    for (a_orig, a_res), row, label in zip(axes, rows, labels):
        img = get_image(row)
        a_orig.imshow(img.convert("L"), cmap="gray")
        a_orig.set_title(f"{label} original {img.width}x{img.height}", fontsize=8)
        a_res.imshow(cache[row], cmap="gray", vmin=0, vmax=255)
        a_res.set_title(f"cached {cache.shape[1]}x{cache.shape[2]}", fontsize=8)
        a_orig.axis("off")
        a_res.axis("off")
    return save(fig, out)
