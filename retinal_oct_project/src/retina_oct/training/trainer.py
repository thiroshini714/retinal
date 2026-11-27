"""Resumable training loop.

Per run directory (on Google Drive):
    params.json   resolved hyperparameters (frozen at first start)
    last.pt       full state after the latest finished epoch (model, optimiser, scheduler, scaler,
                  early-stopping counters, RNG states) - used to resume after a Colab disconnect
    best.pt       model weights with the best validation macro-F1 so far
    history.json  per-epoch metrics
    summary.json  state (running / completed) and headline validation numbers
A run that is already completed is skipped; a partial one resumes from the epoch after last.pt.
At most the epoch in progress at the moment of a disconnect is repeated.
"""

from __future__ import annotations

import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

from ..config import load_json, save_json
from ..models.factory import build_model, count_parameters, input_channels
from ..preprocessing.dataset import class_weights, describe_loader_data, make_loader, select_rows


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _atomic_torch_save(obj: Any, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def make_criterion(name: str, weights: torch.Tensor | None) -> nn.Module:
    if name == "ce":
        return nn.CrossEntropyLoss()
    if name == "weighted_ce":
        return nn.CrossEntropyLoss(weight=weights)
    if name == "label_smoothing":
        return nn.CrossEntropyLoss(label_smoothing=0.1)
    raise ValueError(f"Unknown loss {name!r}")


def make_optimizer(params: dict[str, Any], model: nn.Module) -> torch.optim.Optimizer:
    trainable = [p for p in model.parameters() if p.requires_grad]
    lr, wd = float(params["lr"]), float(params.get("weight_decay", 0.0))
    if params.get("optimizer", "adam") == "adam":
        return torch.optim.Adam(trainable, lr=lr, weight_decay=wd)  # coupled L2 penalty
    if params["optimizer"] == "sgd":
        return torch.optim.SGD(trainable, lr=lr, momentum=0.9, weight_decay=wd)
    raise ValueError(f"Unknown optimizer {params['optimizer']!r}")


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None, amp=False):
    """One pass. Training when ``optimizer`` is given, evaluation otherwise.
    Returns (mean loss, accuracy, macro-F1, y_true, y_pred)."""
    training = optimizer is not None
    model.train(training)
    total_loss, n = 0.0, 0
    y_true, y_pred = [], []
    with torch.set_grad_enabled(training):
        for images, labels, _ in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
                logits = model(images)
                loss = criterion(logits, labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total_loss += float(loss.detach()) * len(labels)
            n += len(labels)
            y_true.append(labels.cpu().numpy())
            y_pred.append(logits.detach().argmax(1).cpu().numpy())
    y_true, y_pred = np.concatenate(y_true), np.concatenate(y_pred)
    return total_loss / n, float((y_true == y_pred).mean()), float(f1_score(y_true, y_pred, average="macro")), y_true, y_pred


def train_experiment(params: dict[str, Any], config: dict[str, Any], frame, cache_path: str | Path,
                     run_dir: Path, train_stats: dict[str, float]) -> dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    summary_path = run_dir / "summary.json"
    if summary_path.exists() and load_json(summary_path).get("state") == "completed":
        print(f"[skip] {run_dir.name} already completed")
        return load_json(summary_path)
    if not (run_dir / "params.json").exists():
        save_json(params, run_dir / "params.json")

    tcfg = config["training"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = int(config["splits"]["seed"])
    seed_everything(seed)
    num_classes = len(config["dataset"]["class_names"])
    data_sel = params["_experiment"]["data"]
    in_ch = input_channels(params)

    train_part = select_rows(frame, "train", data_sel)
    val_part = select_rows(frame, "val")
    bs, workers = int(params["batch_size"]), int(tcfg["num_workers"])
    aug = config["preprocessing"]["augmentation"]
    train_loader = make_loader(cache_path, train_part, in_ch, train_stats, aug, True, bs, workers, seed=seed)
    val_loader = make_loader(cache_path, val_part, in_ch, train_stats, None, False, bs, workers)

    model = build_model(params, num_classes).to(device)
    weights = class_weights(train_part["label_idx"].to_numpy(), num_classes).to(device)
    criterion = make_criterion(params["loss"], weights)
    eval_criterion = nn.CrossEntropyLoss()  # comparable validation loss across loss-function variants
    optimizer = make_optimizer(params, model)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    amp = bool(tcfg["mixed_precision"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    history: dict[str, list] = {k: [] for k in ("epoch", "train_loss", "train_acc", "train_macro_f1", "val_loss",
                                                 "val_acc", "val_macro_f1", "lr", "epoch_seconds", "peak_gpu_mem_mb")}
    start_epoch, best_f1, best_epoch, best_val_loss, bad_epochs = 1, -1.0, 0, float("inf"), 0
    last_path = run_dir / "last.pt"
    if last_path.exists():
        state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        history, best_f1, best_epoch = state["history"], state["best_f1"], state["best_epoch"]
        best_val_loss, bad_epochs = state["best_val_loss"], state["bad_epochs"]
        start_epoch = state["epoch"] + 1
        random.setstate(state["rng"]["python"])
        np.random.set_state(state["rng"]["numpy"])
        torch.set_rng_state(state["rng"]["torch"].cpu())
        print(f"[resume] {run_dir.name} from epoch {start_epoch}")

    summary = {
        "state": "running", "experiment": params["_experiment"], "params": params, "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "train_data": describe_loader_data(train_part), "val_data": describe_loader_data(val_part),
        "class_weights": weights.cpu().tolist(), "parameters": count_parameters(model),
    }
    save_json(summary, summary_path)

    epochs, patience = int(params["epochs"]), int(tcfg["early_stopping_patience"])
    stopped_early = bool(params.get("early_stopping")) and bad_epochs >= patience  # stopped just before a disconnect
    for epoch in range(start_epoch, (epochs if not stopped_early else start_epoch - 1) + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        tr_loss, tr_acc, tr_f1, _, _ = run_epoch(model, train_loader, criterion, device, optimizer, scaler, amp)
        va_loss, va_acc, va_f1, _, _ = run_epoch(model, val_loader, eval_criterion, device, amp=amp)
        scheduler.step(va_loss)
        for key, value in zip(history.keys(), (epoch, tr_loss, tr_acc, tr_f1, va_loss, va_acc, va_f1,
                                                optimizer.param_groups[0]["lr"], time.time() - t0,
                                                torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None)):
            history[key].append(value)
        print(f"{run_dir.name} ep {epoch}/{epochs} | train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
              f"val loss {va_loss:.4f} acc {va_acc:.4f} macroF1 {va_f1:.4f} | {history['epoch_seconds'][-1]:.0f}s")

        if va_f1 > best_f1:
            best_f1, best_epoch = va_f1, epoch
            _atomic_torch_save({"model": model.state_dict(), "params": params, "epoch": epoch,
                                "val_macro_f1": va_f1}, run_dir / "best.pt")
        if va_loss < best_val_loss - 1e-4:
            best_val_loss, bad_epochs = va_loss, 0
        else:
            bad_epochs += 1
        stop_now = bool(params.get("early_stopping")) and bad_epochs >= patience
        _atomic_torch_save({
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(), "epoch": epoch, "history": history, "best_f1": best_f1,
            "best_epoch": best_epoch, "best_val_loss": best_val_loss, "bad_epochs": bad_epochs,
            "rng": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()},
        }, last_path)
        save_json(history, run_dir / "history.json")
        if stop_now:
            stopped_early = True
            print(f"[early stop] validation loss has not improved for {patience} epochs")
            break

    best_idx = history["epoch"].index(best_epoch) if best_epoch in history["epoch"] else -1
    summary.update({
        "state": "completed", "epochs_run": len(history["epoch"]), "stopped_early": stopped_early,
        "best_epoch": best_epoch, "best_val_macro_f1": best_f1,
        "best_val_acc": history["val_acc"][best_idx], "best_val_loss_at_best_epoch": history["val_loss"][best_idx],
        "total_train_seconds": float(sum(history["epoch_seconds"])),
        "mean_epoch_seconds": float(np.mean(history["epoch_seconds"])),
        "peak_gpu_mem_mb": max([m for m in history["peak_gpu_mem_mb"] if m is not None], default=None),
        "final_train_acc": history["train_acc"][-1], "final_val_acc": history["val_acc"][-1],
    })
    save_json(summary, summary_path)
    return summary
