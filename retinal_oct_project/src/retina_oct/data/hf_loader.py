"""Acquire the authentic OCT2017 dataset from the Hugging Face Hub.

Nothing in this module creates, alters or substitutes images. If the download fails the
exception is raised unchanged so the exact error can be reported.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

from ..config import save_json, work_dirs


def _require_datasets():
    try:
        import datasets  # noqa: F401
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "The 'datasets' package is required. In Colab run: pip install -r requirements.txt"
        ) from exc
    import datasets

    return datasets


def resolve_revision(repo_id: str, revision: str) -> dict[str, Any]:
    """Return the commit hash the given revision points to, plus basic repo metadata."""
    from huggingface_hub import HfApi

    info = HfApi().dataset_info(repo_id, revision=revision)
    return {
        "repo_id": repo_id,
        "requested_revision": revision,
        "resolved_commit_sha": info.sha,
        "last_modified": str(getattr(info, "last_modified", "")),
        "card_license": (info.card_data or {}).get("license") if info.card_data else None,
        "files": sorted(s.rfilename for s in (info.siblings or [])),
    }


def find_image_columns(features) -> list[str]:
    datasets = _require_datasets()
    return [name for name, feat in features.items() if isinstance(feat, datasets.Image)]


def load_oct2017(config: dict[str, Any], decode_images: bool = False):
    """Load every Hub split of the repository and concatenate them with a ``_hub_split`` column.

    ``decode_images=False`` keeps each image as ``{"bytes", "path"}`` so the original bytes and the
    original filename can be inspected and hashed without re-encoding.
    Returns ``(dataset, acquisition_record)``.
    """
    datasets = _require_datasets()
    ds_cfg = config["dataset"]
    repo_id, revision = ds_cfg["repo_id"], ds_cfg["revision"]

    record = resolve_revision(repo_id, revision)
    loaded = datasets.load_dataset(repo_id, revision=record["resolved_commit_sha"])
    if isinstance(loaded, datasets.Dataset):  # single split
        loaded = datasets.DatasetDict({"train": loaded})

    wanted = ds_cfg.get("hub_split")
    hub_splits = [wanted] if wanted else list(loaded.keys())

    parts = []
    for name in hub_splits:
        part = loaded[name]
        for column in find_image_columns(part.features):
            part = part.cast_column(column, datasets.Image(decode=decode_images))
        part = part.add_column("_hub_split", [name] * len(part))
        part = part.add_column("_hub_index", list(range(len(part))))
        parts.append(part)
    combined = datasets.concatenate_datasets(parts) if len(parts) > 1 else parts[0]

    record.update(
        {
            "hub_splits": {name: len(loaded[name]) for name in loaded.keys()},
            "hub_splits_used": hub_splits,
            "total_rows_loaded": len(combined),
            "features": {name: str(feat) for name, feat in combined.features.items()},
            "datasets_version": datasets.__version__,
            "acquired_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        }
    )
    save_json(record, work_dirs(config).results_sub("dataset") / "acquisition.json")
    return combined, record
