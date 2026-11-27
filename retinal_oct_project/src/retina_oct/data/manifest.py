"""Build the manifest: one row per real dataset record, with labels, original split, patient IDs,
integrity results and its position in the resized image cache.

This is the single pass over the image bytes. Unreadable images are kept in the manifest with
``readable = False`` and the exact error, so they are counted and reported rather than dropped silently.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import save_json, work_dirs
from ..preprocessing.resize import to_grayscale_square
from . import schema
from .hf_loader import find_image_columns
from .integrity import inspect_image_bytes
from .patient_ids import normalise_field_id, parse_filename, verify_patient_ids

SCAN_COLUMNS = ["source_path", "readable", "error", "format", "width", "height", "mode",
                "num_bytes", "md5", "pixel_md5"]


def cache_filename(config: dict[str, Any]) -> str:
    pre = config["preprocessing"]
    return f"images_{pre['image_size']}_{pre['resize_mode']}.npy"


def resolve_columns(dataset, config: dict[str, Any]) -> dict[str, Any]:
    ds_cfg = config["dataset"]
    columns = dataset.column_names
    image_columns = find_image_columns(dataset.features)
    if not image_columns:
        raise schema.SchemaError(f"No Image feature found. Features: {dataset.features}")
    image_col = ds_cfg["image_column"] if ds_cfg["image_column"] != "auto" else image_columns[0]
    resolved = {
        "image": image_col,
        "label": schema.pick_column(columns, ds_cfg["label_column"], schema.LABEL_CANDIDATES, True, "label"),
        "original_split": schema.pick_column(columns, ds_cfg["original_split_column"], schema.SPLIT_CANDIDATES, False, "original split"),
        "patient": schema.pick_column(columns, ds_cfg["patient_column"], schema.PATIENT_CANDIDATES, False, "patient"),
        "image_id": schema.pick_column(columns, ds_cfg["image_id_column"], schema.IMAGE_ID_CANDIDATES, False, "image id"),
    }
    resolved["other_label_like_columns"] = [
        c for c in columns if c.lower() in schema.LABEL_CANDIDATES and c != resolved["label"]
    ]
    return resolved


def _scan_batch(batch, indices, image_col, cache_path, size, mode):
    cache = np.load(cache_path, mmap_mode="r+")
    out = {key: [] for key in SCAN_COLUMNS}
    for item, row in zip(batch[image_col], indices):
        item = item or {}
        info, image = inspect_image_bytes(item.get("bytes"))
        info["source_path"] = item.get("path")
        if image is not None:
            cache[row] = to_grayscale_square(image, size, mode)
        for key in SCAN_COLUMNS:
            out[key].append(info.get(key))
    cache.flush()
    del cache
    return out


def build_manifest(dataset, config: dict[str, Any], num_proc: int | None = None) -> pd.DataFrame:
    dirs = work_dirs(config)
    out_dir = dirs.results_sub("dataset")
    official = config["dataset"]["class_names"]
    cols = resolve_columns(dataset, config)

    # 1. Real schema, saved for the report.
    summary = schema.describe_dataset(dataset, [cols["image"]])
    summary["resolved_columns"] = cols
    save_json(summary, out_dir / "schema.json")

    # 2. Metadata (no image bytes).
    meta_cols = [c for c in dataset.column_names if c != cols["image"]]
    meta = dataset.select_columns(meta_cols).to_pandas()
    manifest = pd.DataFrame({"row": np.arange(len(meta)), "hub_split": meta["_hub_split"],
                             "hub_index": meta["_hub_index"]})

    class_label_names = summary["class_label_columns"].get(cols["label"])
    manifest["label_raw"] = meta[cols["label"]].astype(str)
    manifest["label"] = [schema.normalise_label(v, class_label_names, official) for v in meta[cols["label"]]]
    manifest["label_idx"] = manifest["label"].map({name: i for i, name in enumerate(official)})

    checks: dict[str, Any] = {}
    for other in cols["other_label_like_columns"]:
        other_names = summary["class_label_columns"].get(other)
        mapped = []
        for v in meta[other]:
            try:
                mapped.append(schema.normalise_label(v, other_names, official))
            except schema.SchemaError:
                mapped.append(str(v))
        checks[f"{cols['label']}_vs_{other}"] = schema.cross_check(list(manifest["label"]), mapped)

    # 3. Original train/test designation - from metadata, never from the Hub split name alone
    #    unless the Hub itself exposes train/test and no metadata column exists.
    if cols["original_split"]:
        manifest["original_split_raw"] = meta[cols["original_split"]].astype(str)
        manifest["original_split"] = [schema.normalise_split(v) for v in meta[cols["original_split"]]]
        split_source = f"metadata column '{cols['original_split']}'"
    elif set(manifest["hub_split"].unique()) >= {"train", "test"}:
        manifest["original_split_raw"] = manifest["hub_split"]
        manifest["original_split"] = [schema.normalise_split(v) for v in manifest["hub_split"]]
        split_source = "Hub splits (no split metadata column exists)"
    else:
        raise schema.SchemaError(
            "No original train/test information found: no split metadata column and the Hub exposes "
            f"only {sorted(manifest['hub_split'].unique())}. Set dataset.original_split_column."
        )
    checks["original_split_source"] = split_source
    checks["hub_split_vs_original_split"] = {
        f"{h} -> {o}": int(n) for (h, o), n in manifest.groupby(["hub_split", "original_split"]).size().items()
    }

    # 4. Identifiers.
    manifest["image_id"] = meta[cols["image_id"]].astype(str) if cols["image_id"] else None
    manifest["patient_id_field"] = (
        [normalise_field_id(v) for v in meta[cols["patient"]]] if cols["patient"] else None
    )

    # 5. Single pass over image bytes: integrity + resized cache (built on fast local disk).
    pre = config["preprocessing"]
    size, mode = int(pre["image_size"]), pre["resize_mode"]
    local_dir = Path(config["paths"].get("local_cache_dir") or dirs.cache)
    local_dir.mkdir(parents=True, exist_ok=True)
    cache_path = local_dir / cache_filename(config)
    np.lib.format.open_memmap(cache_path, mode="w+", dtype=np.uint8, shape=(len(manifest), size, size)).flush()

    scanned = dataset.map(
        _scan_batch, batched=True, batch_size=256, with_indices=True,
        num_proc=num_proc or os.cpu_count(), remove_columns=dataset.column_names,
        fn_kwargs={"image_col": cols["image"], "cache_path": str(cache_path), "size": size, "mode": mode},
        load_from_cache_file=False, desc="Integrity scan + cache",
    ).to_pandas()
    for key in SCAN_COLUMNS:
        manifest[key] = scanned[key].values

    # 6. Patient IDs: field vs filename (path, then image_id), then verification.
    parsed = [parse_filename(p) for p in manifest["source_path"]]
    if cols["image_id"]:
        parsed = [p if p[1] else parse_filename(i) for p, i in zip(parsed, manifest["image_id"])]
    manifest["filename_class"] = [p[0] for p in parsed]
    manifest["filename_patient"] = [p[1] for p in parsed]
    patient_report = verify_patient_ids(manifest)
    if patient_report["source"] == "field":
        manifest["patient_id"] = manifest["patient_id_field"]
    elif patient_report["source"] == "filename":
        manifest["patient_id"] = manifest["filename_patient"]
    else:
        manifest["patient_id"] = None
    save_json(patient_report, out_dir / "patient_id_verification.json")
    save_json(checks, out_dir / "consistency_checks.json")

    manifest.to_csv(dirs.manifest / "manifest.csv", index=False)
    if Path(dirs.cache) != local_dir:
        shutil.copy2(cache_path, Path(dirs.cache) / cache_path.name)  # persist to Drive
    return manifest


def load_manifest(config: dict[str, Any], name: str = "manifest.csv") -> pd.DataFrame:
    path = work_dirs(config).manifest / name
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run the dataset audit stage first (main.py audit)")
    return pd.read_csv(path, dtype={"patient_id": object, "patient_id_field": object,
                                     "filename_patient": object, "image_id": object})


def ensure_local_cache(config: dict[str, Any]) -> Path:
    """Return a readable cache path, copying it from Drive to local disk once per Colab session."""
    dirs = work_dirs(config)
    name = cache_filename(config)
    drive_path = Path(dirs.cache) / name
    local_dir = config["paths"].get("local_cache_dir")
    if local_dir:
        local_path = Path(local_dir) / name
        if local_path.exists() and (not drive_path.exists() or local_path.stat().st_size == drive_path.stat().st_size):
            return local_path
        if drive_path.exists():
            local_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(drive_path, local_path)
            return local_path
    if drive_path.exists():
        return drive_path
    raise FileNotFoundError(f"Image cache {name} not found - run main.py audit first")
