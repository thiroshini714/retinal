"""NumPy neural-network experiments on real OCT2017 images (PDF section 3).

Images come from the resized cache, are block-averaged to ``input_size`` x ``input_size`` and
flattened. Training rows come from the training split and evaluation rows from the validation
split, so the same leakage rules apply as for the CNNs. PyTorch is not used anywhere here.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score  # metric computation only; the network itself is pure NumPy

from ..config import save_json, work_dirs
from ..plotting import plt, save
from ..utils import sample_per_group
from .gradcheck import gradient_check
from .network import MLP, Perceptron
from .optimizers import get_optimizer


def downsample(images: np.ndarray, size: int) -> np.ndarray:
    """Block-average (N, S, S) uint8 images to (N, size, size) float in [0, 1]."""
    n, s, _ = images.shape
    if s % size == 0:
        f = s // size
        return images.reshape(n, size, f, size, f).mean(axis=(2, 4)) / 255.0
    from PIL import Image
    return np.stack([np.asarray(Image.fromarray(im).resize((size, size), Image.BILINEAR)) for im in images]) / 255.0


def sample_rows(frame: pd.DataFrame, split: str, per_class: int, seed: int) -> pd.DataFrame:
    return sample_per_group(frame[frame["split"] == split], "label", per_class, seed)


def build_arrays(frame: pd.DataFrame, cache: np.ndarray, cfg: dict[str, Any], class_names: list[str]):
    seed = int(cfg["seed"])
    tr = sample_rows(frame, "train", int(cfg["samples_per_class_train"]), seed)
    va = sample_rows(frame, "val", int(cfg["samples_per_class_val"]), seed)
    size = int(cfg["input_size"])
    x_tr = downsample(cache[np.sort(tr["row"].to_numpy())], size).reshape(len(tr), -1)
    y_tr = tr.set_index("row").loc[np.sort(tr["row"].to_numpy()), "label"].map(class_names.index).to_numpy()
    x_va = downsample(cache[np.sort(va["row"].to_numpy())], size).reshape(len(va), -1)
    y_va = va.set_index("row").loc[np.sort(va["row"].to_numpy()), "label"].map(class_names.index).to_numpy()
    mean, std = x_tr.mean(), x_tr.std() + 1e-8  # statistics from training rows only
    return (x_tr - mean) / std, y_tr, (x_va - mean) / std, y_va, {
        "train_class_counts": {k: int(v) for k, v in tr["label"].value_counts().sort_index().items()},
        "val_class_counts": {k: int(v) for k, v in va["label"].value_counts().sort_index().items()},
        "feature_dim": int(x_tr.shape[1]), "normalisation": {"mean": float(mean), "std": float(std)},
    }


def train_mlp(x_tr, y_tr, x_va, y_va, sizes, activation, optimizer, lr, epochs, batch_size, seed, weight_decay=0.0):
    rng = np.random.default_rng(seed)
    model = MLP(sizes, activation=activation, seed=seed)
    opt = get_optimizer(optimizer, lr, weight_decay)
    hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "val_macro_f1": []}
    start = time.time()
    for _ in range(epochs):
        model.train_epoch(x_tr, y_tr, opt, batch_size, rng)
        tl, ta = model.evaluate(x_tr, y_tr)
        vl, vacc = model.evaluate(x_va, y_va)
        hist["train_loss"].append(tl)
        hist["train_acc"].append(ta)
        hist["val_loss"].append(vl)
        hist["val_acc"].append(vacc)
        hist["val_macro_f1"].append(float(f1_score(y_va, model.predict(x_va), average="macro")))
    hist["seconds"] = time.time() - start
    return model, hist


def _plot_curves(runs: dict[str, dict], title: str, out) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    colors = ["#257de0", "#f47230", "#00b894", "#f2a600"]
    for color, (name, h) in zip(colors, runs.items()):
        ep = np.arange(1, len(h["train_loss"]) + 1)
        axes[0].plot(ep, h["train_loss"], color=color, label=f"{name} train")
        axes[0].plot(ep, h["val_loss"], color=color, linestyle="--", label=f"{name} val")
        axes[1].plot(ep, h["train_acc"], color=color, label=f"{name} train")
        axes[1].plot(ep, h["val_acc"], color=color, linestyle="--", label=f"{name} val")
    axes[0].set(title="Loss", xlabel="Epoch", ylabel="Cross-entropy")
    axes[1].set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy")
    axes[1].legend(fontsize=7, ncol=2)
    fig.suptitle(title, fontweight="bold")
    save(fig, out)


def run_numpy_experiments(config: dict[str, Any], frame: pd.DataFrame, cache: np.ndarray) -> dict[str, Any]:
    cfg = config["numpy_nn"]
    class_names = config["dataset"]["class_names"]
    dirs = work_dirs(config)
    out = dirs.results_sub("numpy_nn")
    figs = dirs.figures / "numpy_nn"
    x_tr, y_tr, x_va, y_va, data_info = build_arrays(frame, cache, cfg, class_names)
    sizes = [x_tr.shape[1], *cfg["hidden_sizes"], len(class_names)]
    epochs, bs, seed = int(cfg["epochs"]), int(cfg["batch_size"]), int(cfg["seed"])
    results: dict[str, Any] = {"data": data_info, "architecture": sizes}

    # 1. Gradient check on 8 real training vectors with a small network.
    small = MLP([x_tr.shape[1], 16, len(class_names)], activation="tanh", seed=seed)
    results["gradient_check"] = gradient_check(small, x_tr[:8], y_tr[:8])

    # 2. Perceptron: NORMAL (0) vs any disease (1).
    normal = class_names.index("NORMAL")
    yb_tr, yb_va = (y_tr != normal).astype(int), (y_va != normal).astype(int)
    perc = Perceptron(x_tr.shape[1], lr=0.01, seed=seed)
    rng = np.random.default_rng(seed)
    p_hist = {"mistakes": [], "train_acc": [], "val_acc": []}
    for _ in range(epochs):
        p_hist["mistakes"].append(perc.fit_epoch(x_tr, yb_tr, rng))
        p_hist["train_acc"].append(float((perc.predict(x_tr) == yb_tr).mean()))
        p_hist["val_acc"].append(float((perc.predict(x_va) == yb_va).mean()))
    results["perceptron_normal_vs_disease"] = p_hist

    # 3. Activation comparison (same optimiser, seed, data).
    act_runs = {}
    for act in ("relu", "sigmoid", "tanh"):
        _, act_runs[act] = train_mlp(x_tr, y_tr, x_va, y_va, sizes, act, "adam", 1e-3, epochs, bs, seed)
    results["activation_comparison"] = act_runs

    # 4. Optimiser comparison with ReLU.
    opt_runs = {}
    for opt, lr in (("sgd", 0.05), ("momentum", 0.01), ("adam", 1e-3)):
        _, opt_runs[f"{opt} (lr={lr})"] = train_mlp(x_tr, y_tr, x_va, y_va, sizes, "relu", opt, lr, epochs, bs, seed)
    results["optimizer_comparison"] = opt_runs

    # 5. L2 regularisation effect.
    l2_runs = {}
    for wd in (0.0, 1e-3, 1e-2):
        _, l2_runs[f"L2={wd}"] = train_mlp(x_tr, y_tr, x_va, y_va, sizes, "relu", "adam", 1e-3, epochs, bs, seed, wd)
    results["l2_comparison"] = l2_runs

    save_json(results, out / "numpy_nn_results.json")
    _plot_curves(act_runs, "NumPy MLP - activation functions (real OCT, 32x32)", figs / "activations.png")
    _plot_curves(opt_runs, "NumPy MLP - optimisers (ReLU)", figs / "optimizers.png")
    _plot_curves(l2_runs, "NumPy MLP - L2 regularisation (ReLU, Adam)", figs / "l2.png")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ep = np.arange(1, epochs + 1)
    ax.plot(ep, p_hist["train_acc"], color="#257de0", label="train")
    ax.plot(ep, p_hist["val_acc"], color="#f47230", label="val")
    ax.set(title="Perceptron: NORMAL vs disease", xlabel="Epoch", ylabel="Accuracy")
    ax.legend()
    save(fig, figs / "perceptron.png")
    return results
