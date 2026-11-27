"""Stage runners for the data part of the pipeline (called by main.py and the Colab notebook)."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..config import load_json, save_json, work_dirs
from . import visualize
from .hf_loader import load_oct2017
from .manifest import build_manifest, ensure_local_cache, load_manifest, resolve_columns
from .splits import assign_splits, make_tuning_subset
from .statistics import dataset_statistics, pixel_mean_std

SPLIT_MANIFEST = "manifest_splits.csv"


def run_audit(config: dict[str, Any], num_proc: int | None = None, rebuild: bool = False) -> dict[str, Any]:
    """Acquire the dataset, build the manifest + cache, compute statistics and draw the dataset figures."""
    dirs = work_dirs(config)
    out = dirs.results_sub("dataset")
    figs = dirs.figures / "dataset"
    dataset, record = load_oct2017(config, decode_images=False)

    manifest_path = dirs.manifest / "manifest.csv"
    if manifest_path.exists() and not rebuild:
        manifest = load_manifest(config)
        print(f"Reusing existing manifest ({len(manifest)} rows). Pass rebuild=True to rescan.")
    else:
        manifest = build_manifest(dataset, config, num_proc=num_proc)

    class_names = config["dataset"]["class_names"]
    stats = dataset_statistics(manifest, class_names)
    save_json(stats, out / "dataset_statistics.json")

    image_col = resolve_columns(dataset, config)["image"]
    get_image = visualize.original_image_getter(dataset, image_col)
    for label in class_names:
        visualize.sample_grid(manifest, get_image, label, figs / f"samples_{label}.png")
    visualize.class_distribution(stats, figs)
    visualize.split_distribution(stats["class_by_original_split"], "Original split x class",
                                 figs / "original_split_distribution.png")
    visualize.dimension_analysis(manifest, figs / "image_dimensions.png")

    cache = np.load(ensure_local_cache(config), mmap_mode="r")
    readable = manifest[manifest["readable"].astype(bool)]
    picks = readable.groupby("label").head(1)
    visualize.preprocessing_preview(get_image, cache, picks["row"].tolist(), picks["label"].tolist(),
                                    figs / "preprocessing_preview.png")
    return {"acquisition": record, "statistics": stats,
            "patient_ids": load_json(out / "patient_id_verification.json")}


def run_splits(config: dict[str, Any]) -> dict[str, Any]:
    """Assign train/val/test with the leakage audit, build the tuning subset, compute train pixel stats."""
    dirs = work_dirs(config)
    out = dirs.results_sub("dataset")
    manifest = load_manifest(config)
    patient_report = load_json(out / "patient_id_verification.json")

    frame, split_report = assign_splits(manifest, config, patient_report)
    in_subset, subset_report = make_tuning_subset(frame, config, bool(patient_report.get("verified")))
    frame["in_tuning_subset"] = in_subset

    cache = np.load(ensure_local_cache(config), mmap_mode="r")
    train_rows = frame.loc[frame["split"] == "train", "row"].to_numpy()
    split_report["train_pixel_stats"] = pixel_mean_std(cache, train_rows)

    frame.to_csv(dirs.manifest / SPLIT_MANIFEST, index=False)
    save_json(split_report, out / "split_report.json")
    save_json(subset_report, out / "tuning_subset.json")

    visualize.split_distribution(split_report["split_by_class"], "Final train / val / test x class",
                                 dirs.figures / "dataset" / "final_split_distribution.png")
    subset_table = {"tuning subset": subset_report["subset_class_counts"],
                    "full train": split_report["split_by_class"].get("train", {})}
    visualize.split_distribution(subset_table, "Tuning subset vs full training split",
                                 dirs.figures / "dataset" / "tuning_subset_distribution.png")
    return {"splits": split_report, "tuning_subset": subset_report}


def load_split_manifest(config: dict[str, Any]):
    return load_manifest(config, SPLIT_MANIFEST)


def train_pixel_stats(config: dict[str, Any]) -> dict[str, float]:
    return load_json(work_dirs(config).results_sub("dataset") / "split_report.json")["train_pixel_stats"]
