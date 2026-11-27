"""Evaluation figures: training curves, confusion matrices, per-class and comparison charts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..plotting import CLASS_COLORS, SECOND, SINGLE, TEXT, plt, save


def training_curves(history: dict[str, list], title: str, out: Path) -> Path:
    ep = history["epoch"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    a1.plot(ep, history["train_loss"], color=SINGLE, label="train")
    a1.plot(ep, history["val_loss"], color=SECOND, label="validation")
    a1.set(title="Loss", xlabel="Epoch", ylabel="Cross-entropy")
    a2.plot(ep, history["train_acc"], color=SINGLE, label="train")
    a2.plot(ep, history["val_acc"], color=SECOND, label="validation")
    a2.set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy")
    best = int(np.argmax(history["val_macro_f1"]))
    for ax in (a1, a2):
        ax.axvline(ep[best], color="#9c9c9c", linestyle=":", linewidth=1)
        ax.legend()
    a2.annotate(f"best val macro-F1 @ epoch {ep[best]}", (ep[best], history["val_acc"][best]),
                xytext=(5, -15), textcoords="offset points", fontsize=8, color=TEXT)
    fig.suptitle(title, fontweight="bold")
    return save(fig, out)


def confusion_matrix_plot(cm: list[list[int]], class_names: list[str], title: str, out: Path) -> Path:
    cm = np.asarray(cm)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.grid(False)
    for i in range(len(cm)):
        for j in range(len(cm)):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.1%}", ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.6 else TEXT)
    ax.set_xticks(range(len(class_names)), class_names)
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set(xlabel="Predicted", ylabel="True", title=title)
    return save(fig, out)


def per_class_bars(metrics: dict[str, Any], class_names: list[str], title: str, out: Path) -> Path:
    keys = ["precision", "recall", "f1"]
    x = np.arange(len(class_names))
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    colors = [SINGLE, SECOND, "#00b894"]
    for i, (key, color) in enumerate(zip(keys, colors)):
        vals = [metrics["per_class"][c][key] for c in class_names]
        ax.bar(x + (i - 1) * 0.26, vals, 0.24, color=color, label=key)
    ax.set_xticks(x, class_names)
    ax.set_ylim(0, 1.05)
    ax.set(ylabel="Score", title=title)
    ax.legend(ncol=3, loc="lower right")
    return save(fig, out)


def comparison_bars(table: pd.DataFrame, metric: str, title: str, out: Path, label_col: str = "model") -> Path:
    data = table.sort_values(metric)
    fig, ax = plt.subplots(figsize=(7.5, 0.45 * len(data) + 1.2))
    bars = ax.barh(data[label_col], data[metric], color=SINGLE, height=0.6)
    ax.bar_label(bars, labels=[f"{v:.4f}" for v in data[metric]], padding=3, fontsize=8)
    ax.set_xlim(0, min(1.0, data[metric].max() * 1.12) if data[metric].max() <= 1 else data[metric].max() * 1.15)
    ax.set(xlabel=metric, title=title)
    return save(fig, out)


def grid_heatmap(table: pd.DataFrame, rows: str, cols: str, value: str, title: str, out: Path) -> Path:
    pivot = table.pivot(index=rows, columns=cols, values=value)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.imshow(pivot.values, cmap="Blues")
    ax.grid(False)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            ax.text(j, i, "-" if pd.isna(v) else f"{v:.4f}", ha="center", va="center", fontsize=9)
    ax.set_xticks(range(pivot.shape[1]), [f"{c:g}" if isinstance(c, float) else c for c in pivot.columns])
    ax.set_yticks(range(pivot.shape[0]), pivot.index)
    ax.set(xlabel=cols, ylabel=rows, title=title)
    return save(fig, out)


def overlay_val_curves(histories: dict[str, dict], key: str, title: str, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7.5, 4))
    palette = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
    for color, (name, h) in zip(palette, histories.items()):
        ax.plot(h["epoch"], h[key], color=color, label=name)
    ax.set(xlabel="Epoch", ylabel=key, title=title)
    ax.legend(fontsize=7)
    return save(fig, out)


def class_color(name: str) -> str:
    return CLASS_COLORS.get(name, SINGLE)
