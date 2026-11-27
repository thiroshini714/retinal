"""Evaluation stages: test-set evaluation (final models only), tuning/comparison tables, efficiency,
misclassification analysis, Grad-CAM and export of the best model.

Model *selection* uses validation macro-F1 only. Test metrics are reported, never used to choose.
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from ..config import PROJECT_ROOT, load_json, save_json, work_dirs
from ..data.manifest import ensure_local_cache
from ..data.stage import load_split_manifest, train_pixel_stats
from ..models.factory import build_model, count_parameters, gradcam_layer, input_channels
from ..plotting import plt, save
from ..preprocessing.dataset import make_loader
from ..preprocessing.transforms import build_transforms
from ..tuning import registry as reg
from ..utils import sample_per_group
from . import plots
from .metrics import compute_metrics, top_confusions


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_trained(config, exp_id: str):
    run_dir = work_dirs(config).runs / exp_id
    summary = load_json(run_dir / "summary.json")
    if summary.get("state") != "completed":
        raise RuntimeError(f"{exp_id} has not completed training")
    ckpt = torch.load(run_dir / "best.pt", map_location=_device(), weights_only=False)
    params = ckpt["params"]
    model = build_model(params, len(config["dataset"]["class_names"]), pretrained=False)
    model.load_state_dict(ckpt["model"])
    return model.to(_device()).eval(), params, summary


@torch.no_grad()
def predict_loader(model, loader):
    device = next(model.parameters()).device
    probs, labels, rows = [], [], []
    for images, y, r in loader:
        probs.append(torch.softmax(model(images.to(device)), dim=1).float().cpu().numpy())
        labels.append(y.numpy())
        rows.append(r.numpy())
    return np.concatenate(probs), np.concatenate(labels), np.concatenate(rows)


# ----------------------------------------------------------------------------- test evaluation
def evaluate_on_test(config: dict[str, Any], exp_id: str) -> dict[str, Any]:
    registry = reg.load_registry()
    if not reg.get_experiment(registry, exp_id)["final"]:
        raise PermissionError(f"{exp_id} is a tuning run. Only final experiments are evaluated on the official test set.")
    class_names = config["dataset"]["class_names"]
    out = work_dirs(config).results_sub(f"evaluation/{exp_id}")
    model, params, summary = load_trained(config, exp_id)
    frame = load_split_manifest(config)
    test = frame[frame["split"] == "test"]
    loader = make_loader(ensure_local_cache(config), test, input_channels(params), train_pixel_stats(config),
                         None, False, 64, int(config["training"]["num_workers"]))
    probs, y_true, rows = predict_loader(model, loader)
    y_pred = probs.argmax(1)
    metrics = compute_metrics(y_true, y_pred, class_names, probs)
    metrics["top_confusions"] = top_confusions(metrics["confusion_matrix"], class_names)
    metrics["experiment"] = exp_id
    metrics["selected_checkpoint_epoch"] = summary["best_epoch"]

    pred_df = pd.DataFrame({"row": rows, "true": [class_names[i] for i in y_true],
                            "pred": [class_names[i] for i in y_pred], "confidence": probs.max(1)})
    for i, name in enumerate(class_names):
        pred_df[f"p_{name}"] = probs[:, i]
    pred_df.to_csv(out / "test_predictions.csv", index=False)
    save_json(metrics, out / "test_metrics.json")
    (out / "classification_report.txt").write_text(metrics["classification_report"])
    plots.confusion_matrix_plot(metrics["confusion_matrix"], class_names, f"{exp_id} - test", out / "confusion_matrix.png")
    plots.per_class_bars(metrics, class_names, f"{exp_id} - per-class test performance", out / "per_class.png")
    plots.training_curves(load_json(work_dirs(config).runs / exp_id / "history.json"), exp_id, out / "training_curves.png")
    return metrics


# ----------------------------------------------------------------------------- efficiency
def measure_efficiency(config: dict[str, Any], exp_id: str, n_images: int = 64) -> dict[str, Any]:
    """Parameters, checkpoint size, GPU and CPU inference latency on real test images."""
    model, params, summary = load_trained(config, exp_id)
    frame = load_split_manifest(config)
    rows = frame.loc[frame["split"] == "test", "row"].to_numpy()[:n_images]
    cache = np.load(ensure_local_cache(config), mmap_mode="r")
    tf = build_transforms(input_channels(params), train_pixel_stats(config), None, train=False)
    batch = torch.stack([tf(np.array(cache[r])) for r in rows])
    result = {"experiment": exp_id, "parameters": count_parameters(model),
              "checkpoint_mb": (work_dirs(config).runs / exp_id / "best.pt").stat().st_size / 2**20,
              "total_train_seconds": summary.get("total_train_seconds"),
              "mean_epoch_seconds": summary.get("mean_epoch_seconds"),
              "epochs_run": summary.get("epochs_run"), "peak_train_gpu_mem_mb": summary.get("peak_gpu_mem_mb")}

    def latency(device, single_runs=30):
        m = model.to(device).eval()
        x1, xb = batch[:1].to(device), batch.to(device)
        with torch.no_grad():
            for _ in range(5):
                m(x1)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(single_runs):
                m(x1)
            if device.type == "cuda":
                torch.cuda.synchronize()
            single = (time.perf_counter() - t) / single_runs * 1000
            t = time.perf_counter()
            m(xb)
            if device.type == "cuda":
                torch.cuda.synchronize()
            batch_ms = (time.perf_counter() - t) * 1000
        return {"single_image_ms": single, f"batch_{len(batch)}_images_per_second": len(batch) / (batch_ms / 1000)}

    if torch.cuda.is_available():
        result["gpu"] = {"name": torch.cuda.get_device_name(0), **latency(torch.device("cuda"))}
    result["cpu"] = {"threads": torch.get_num_threads(), **latency(torch.device("cpu"), single_runs=10)}
    model.to(_device())
    save_json(result, work_dirs(config).results_sub(f"evaluation/{exp_id}") / "efficiency.json")
    return result


# ----------------------------------------------------------------------------- tables & comparison
def tuning_tables(config: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Validation results of every tuning group, with figures (no test data involved)."""
    registry = reg.load_registry()
    dirs = work_dirs(config)
    out = dirs.results_sub("tuning")
    tables = {}
    for group in ("cnn_grid", "cnn_activation", "cnn_loss", "cnn_regularisation"):
        rows, histories = [], {}
        for exp_id in reg.group_ids(registry, group):
            s = reg.run_summary(dirs.runs, exp_id)
            if not s or s.get("state") != "completed":
                continue
            p = s["params"]
            rows.append({"id": exp_id, "variant": exp_id.split("__", 1)[1], "batch_size": p["batch_size"], "lr": p["lr"],
                         "activation": p["activation"], "loss": p["loss"], "batch_norm": p["batch_norm"],
                         "dropout": p["dropout"], "weight_decay": p["weight_decay"], "early_stopping": p["early_stopping"],
                         "epochs_run": s["epochs_run"], "best_epoch": s["best_epoch"],
                         "best_val_macro_f1": s["best_val_macro_f1"], "best_val_acc": s["best_val_acc"],
                         "final_train_acc": s["final_train_acc"], "final_val_acc": s["final_val_acc"],
                         "train_val_acc_gap": s["final_train_acc"] - s["final_val_acc"],
                         "mean_epoch_seconds": s["mean_epoch_seconds"]})
            history = load_json(dirs.runs / exp_id / "history.json")
            histories[rows[-1]["variant"]] = history
            plots.training_curves(history, exp_id, dirs.figures / "tuning" / f"{exp_id}.png")
        if not rows:
            continue
        table = pd.DataFrame(rows)
        table.to_csv(out / f"{group}.csv", index=False)
        tables[group] = table
        if group == "cnn_grid":
            plots.grid_heatmap(table, "batch_size", "lr", "best_val_macro_f1",
                               "Custom CNN: validation macro-F1 (tuning subset)", dirs.figures / "tuning" / "cnn_grid_heatmap.png")
        else:
            plots.comparison_bars(table, "best_val_macro_f1", f"{group}: validation macro-F1",
                                  dirs.figures / "tuning" / f"{group}_bars.png", label_col="variant")
            plots.overlay_val_curves(histories, "val_loss", f"{group}: validation loss",
                                     dirs.figures / "tuning" / f"{group}_val_loss.png")
    return tables


def final_comparison(config: dict[str, Any]) -> pd.DataFrame:
    registry = reg.load_registry()
    dirs = work_dirs(config)
    rows = []
    for exp in reg.expand(registry):
        if not exp["final"]:
            continue
        s = reg.run_summary(dirs.runs, exp["id"])
        mpath = dirs.results / "evaluation" / exp["id"] / "test_metrics.json"
        epath = dirs.results / "evaluation" / exp["id"] / "efficiency.json"
        if not s or s.get("state") != "completed" or not mpath.exists():
            continue
        m = load_json(mpath)
        e = load_json(epath) if epath.exists() else {}
        p = s["params"]
        rows.append({
            "model": exp["id"].split("__", 1)[1] if exp["group"] == "transfer" else "custom_cnn",
            "id": exp["id"], "architecture": p["model"], "mode": p.get("mode", "scratch"),
            "val_macro_f1": s["best_val_macro_f1"], "val_acc": s["best_val_acc"],
            "test_accuracy": m["accuracy"], "test_macro_precision": m["macro_precision"],
            "test_macro_recall": m["macro_recall"], "test_macro_f1": m["macro_f1"],
            "test_weighted_f1": m["weighted_f1"], "test_recall_gap": m["recall_gap_max_minus_min"],
            "params_total": s["parameters"]["total"], "params_trainable": s["parameters"]["trainable"],
            "epochs_run": s["epochs_run"], "train_minutes": s["total_train_seconds"] / 60,
            "gpu_ms_per_image": e.get("gpu", {}).get("single_image_ms"),
            "cpu_ms_per_image": e.get("cpu", {}).get("single_image_ms"),
            "checkpoint_mb": e.get("checkpoint_mb"),
        })
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    table = table.sort_values("val_macro_f1", ascending=False)
    out = dirs.results_sub("comparison")
    table.to_csv(out / "final_model_comparison.csv", index=False)
    for metric in ("val_macro_f1", "test_accuracy", "test_macro_f1"):
        plots.comparison_bars(table, metric, f"Final models - {metric}", dirs.figures / "comparison" / f"{metric}.png")
    histories = {r["model"]: load_json(dirs.runs / r["id"] / "history.json") for _, r in table.iterrows() if r["mode"] != "scratch"}
    if histories:
        plots.overlay_val_curves(histories, "val_macro_f1", "Transfer learning: validation macro-F1",
                                 dirs.figures / "comparison" / "transfer_val_f1.png")
    return table


def select_best(config: dict[str, Any]) -> dict[str, Any]:
    """Best final model by validation macro-F1 (never by test metrics)."""
    registry = reg.load_registry()
    runs = work_dirs(config).runs
    candidates = {e["id"]: reg.run_summary(runs, e["id"]) for e in reg.expand(registry) if e["final"]}
    done = {k: v for k, v in candidates.items() if v and v.get("state") == "completed"}
    if not done:
        raise RuntimeError("No final experiment has completed")
    best = max(done, key=lambda k: done[k]["best_val_macro_f1"])
    return {"id": best, "val_macro_f1": done[best]["best_val_macro_f1"], "completed_final_runs": sorted(done),
            "pending_final_runs": sorted(set(candidates) - set(done))}


# ----------------------------------------------------------------------------- misclassification
def misclassification_analysis(config: dict[str, Any], exp_id: str, per_pair: int = 4) -> dict[str, Any]:
    class_names = config["dataset"]["class_names"]
    out = work_dirs(config).results_sub(f"evaluation/{exp_id}")
    preds = pd.read_csv(out / "test_predictions.csv")
    wrong = preds[preds["true"] != preds["pred"]]
    cache = np.load(ensure_local_cache(config), mmap_mode="r")
    pairs = wrong.groupby(["true", "pred"]).size().sort_values(ascending=False)
    summary = {"experiment": exp_id, "misclassified": int(len(wrong)), "test_images": int(len(preds)),
               "by_pair": {f"{t} -> {p}": int(n) for (t, p), n in pairs.items()},
               "mean_confidence_wrong": float(wrong["confidence"].mean()) if len(wrong) else None,
               "mean_confidence_correct": float(preds.loc[preds["true"] == preds["pred"], "confidence"].mean())}
    wrong.sort_values("confidence", ascending=False).to_csv(out / "misclassified.csv", index=False)
    top_pairs = list(pairs.index[:4])
    if top_pairs:
        fig, axes = plt.subplots(len(top_pairs), per_pair, figsize=(2.8 * per_pair, 2.6 * len(top_pairs)))
        axes = np.atleast_2d(axes)
        for r, (t, p) in enumerate(top_pairs):
            sel = wrong[(wrong["true"] == t) & (wrong["pred"] == p)].nlargest(per_pair, "confidence")
            for c in range(per_pair):
                ax = axes[r, c]
                ax.axis("off")
                if c < len(sel):
                    rec = sel.iloc[c]
                    ax.imshow(cache[int(rec["row"])], cmap="gray")
                    ax.set_title(f"true {t} -> {p}\nconf {rec['confidence']:.2f}", fontsize=8)
        fig.suptitle(f"Most confident test errors - {exp_id}", fontweight="bold")
        save(fig, out / "misclassified_gallery.png")
    save_json(summary, out / "misclassification_summary.json")
    return summary


# ----------------------------------------------------------------------------- Grad-CAM
def gradcam_figures(config: dict[str, Any], exp_id: str, per_class: int = 3, seed: int = 0) -> list[Path]:
    """For each class: correct and misclassified real test images with Grad-CAM overlays."""
    from ..explainability.gradcam import GradCAM, overlay

    class_names = config["dataset"]["class_names"]
    out = work_dirs(config).results_sub(f"evaluation/{exp_id}/gradcam")
    model, params, _ = load_trained(config, exp_id)
    cam = GradCAM(model, gradcam_layer(params))
    preds = pd.read_csv(work_dirs(config).results / "evaluation" / exp_id / "test_predictions.csv")
    cache = np.load(ensure_local_cache(config), mmap_mode="r")
    tf = build_transforms(input_channels(params), train_pixel_stats(config), None, train=False)
    paths = []
    for kind, mask in (("correct", preds["true"] == preds["pred"]), ("misclassified", preds["true"] != preds["pred"])):
        chosen = sample_per_group(preds[mask], "true", per_class, seed)
        if chosen.empty:
            continue
        fig, axes = plt.subplots(len(chosen), 3, figsize=(8.4, 2.7 * len(chosen)))
        axes = np.atleast_2d(axes)
        for (a0, a1, a2), (_, rec) in zip(axes, chosen.iterrows()):
            img = np.array(cache[int(rec["row"])])
            heat, probs = cam(tf(img).unsqueeze(0).to(_device()))
            gray = img / 255.0
            a0.imshow(gray, cmap="gray")
            a0.set_title(f"true {rec['true']}", fontsize=8)
            a1.imshow(heat, cmap="jet", vmin=0, vmax=1)
            a1.set_title(f"Grad-CAM for predicted {rec['pred']}", fontsize=8)
            a2.imshow(overlay(gray, heat))
            a2.set_title(f"overlay (p={probs.max():.2f})", fontsize=8)
            for ax in (a0, a1, a2):
                ax.axis("off")
        fig.suptitle(f"Grad-CAM - {kind} test images - {exp_id}", fontweight="bold")
        paths.append(save(fig, out / f"gradcam_{kind}.png"))
    cam.remove()
    return paths


def gradcam_model_comparison(config: dict[str, Any], exp_ids: list[str], n_images: int = 4, seed: int = 0) -> Path:
    """Same real test images explained by several models side by side."""
    from ..explainability.gradcam import GradCAM, overlay

    class_names = config["dataset"]["class_names"]
    frame = load_split_manifest(config)
    test = frame[frame["split"] == "test"]
    picks = sample_per_group(test, "label", 1, seed).head(n_images)
    cache = np.load(ensure_local_cache(config), mmap_mode="r")
    fig, axes = plt.subplots(len(picks), len(exp_ids) + 1, figsize=(2.6 * (len(exp_ids) + 1), 2.7 * len(picks)))
    axes = np.atleast_2d(axes)
    for c, exp_id in enumerate(exp_ids, start=1):
        model, params, _ = load_trained(config, exp_id)
        cam = GradCAM(model, gradcam_layer(params))
        tf = build_transforms(input_channels(params), train_pixel_stats(config), None, train=False)
        for r, (_, rec) in enumerate(picks.iterrows()):
            img = np.array(cache[int(rec["row"])])
            heat, probs = cam(tf(img).unsqueeze(0).to(_device()))
            axes[r, c].imshow(overlay(img / 255.0, heat))
            axes[r, c].set_title(f"{exp_id.split('__')[1]}\npred {class_names[int(probs.argmax())]}", fontsize=7)
            axes[r, c].axis("off")
        cam.remove()
        del model
    for r, (_, rec) in enumerate(picks.iterrows()):
        axes[r, 0].imshow(cache[int(rec["row"])], cmap="gray")
        axes[r, 0].set_title(f"original ({rec['label']})", fontsize=8)
        axes[r, 0].axis("off")
    return save(fig, work_dirs(config).figures / "comparison" / "gradcam_model_comparison.png")


# ----------------------------------------------------------------------------- export
def export_best(config: dict[str, Any], copy_to_repo: bool = True) -> dict[str, Any]:
    choice = select_best(config)
    exp_id = choice["id"]
    dirs = work_dirs(config)
    ckpt = torch.load(dirs.runs / exp_id / "best.pt", map_location="cpu", weights_only=False)
    export_dir = dirs.root / "export"
    export_dir.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt["model"], export_dir / "best_model.pt")
    test_metrics_path = dirs.results / "evaluation" / exp_id / "test_metrics.json"
    card = {
        "experiment": exp_id, "selection": choice, "class_names": config["dataset"]["class_names"],
        "params": ckpt["params"], "checkpoint_epoch": ckpt["epoch"],
        "preprocessing": {"image_size": config["preprocessing"]["image_size"],
                          "resize_mode": config["preprocessing"]["resize_mode"],
                          "train_pixel_stats": train_pixel_stats(config), "grayscale": True},
        "dataset": load_json(dirs.results / "dataset" / "acquisition.json")["repo_id"],
        "dataset_revision": load_json(dirs.results / "dataset" / "acquisition.json")["resolved_commit_sha"],
        "test_metrics": ({k: load_json(test_metrics_path)[k] for k in ("accuracy", "macro_f1", "weighted_f1")}
                         if test_metrics_path.exists() else None),
        "intended_use": "Educational prototype for OCT image classification. Not a clinical diagnostic tool.",
    }
    save_json(card, export_dir / "model_card.json")
    if copy_to_repo:
        repo_models = PROJECT_ROOT / "models"
        repo_models.mkdir(exist_ok=True)
        shutil.copy2(export_dir / "best_model.pt", repo_models / "best_model.pt")
        shutil.copy2(export_dir / "model_card.json", repo_models / "model_card.json")
    return card
