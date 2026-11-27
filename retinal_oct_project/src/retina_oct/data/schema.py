"""Inspect the real dataset schema and resolve which columns hold labels, splits and identifiers.

Column detection only *proposes* a column from a list of known names; it never invents data.
If a required column cannot be resolved, :class:`SchemaError` explains what was found.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable

LABEL_CANDIDATES = ["label", "diagnosis", "labels", "class", "category"]
SPLIT_CANDIDATES = ["split", "original_split", "subset", "set", "partition"]
PATIENT_CANDIDATES = ["patient_id", "patientid", "patient", "subject_id", "subject"]
IMAGE_ID_CANDIDATES = ["image_id", "filename", "file_name", "image_name", "id", "path"]

SPLIT_ALIASES = {
    "train": "train", "training": "train", "tr": "train",
    "test": "test", "testing": "test", "te": "test",
    "val": "val", "valid": "val", "validation": "val",
}


class SchemaError(RuntimeError):
    """Raised when the actual schema does not support a required step."""


def pick_column(columns: Iterable[str], configured: str, candidates: list[str], required: bool, role: str):
    """Return the configured column, or the first candidate present when configured is 'auto'."""
    columns = list(columns)
    if configured and configured != "auto":
        if configured not in columns:
            raise SchemaError(f"Configured {role} column '{configured}' not in dataset columns {columns}")
        return configured
    lowered = {c.lower(): c for c in columns}
    for name in candidates:
        if name in lowered:
            return lowered[name]
    if required:
        raise SchemaError(
            f"Could not detect the {role} column. Dataset columns: {columns}. "
            f"Set it explicitly in configs/config.yaml."
        )
    return None


def normalise_label(value: Any, class_label_names: list[str] | None, official: list[str]) -> str:
    """Map a raw label (ClassLabel int or string) onto an official class name, or raise."""
    if class_label_names is not None and isinstance(value, (int,)) and not isinstance(value, bool):
        value = class_label_names[value]
    text = str(value).strip().upper()
    if text not in official:
        raise SchemaError(f"Label value {value!r} does not match the official classes {official}")
    return text


def normalise_split(value: Any) -> str:
    text = str(value).strip().lower()
    if text not in SPLIT_ALIASES:
        raise SchemaError(f"Unrecognised original split value {value!r}; known: {sorted(SPLIT_ALIASES)}")
    return SPLIT_ALIASES[text]


def describe_dataset(dataset, image_columns: list[str], sample_rows: int = 5) -> dict[str, Any]:
    """Summarise the real schema: features, row count, sample metadata and value counts."""
    from datasets import ClassLabel

    meta_columns = [c for c in dataset.column_names if c not in image_columns]
    summary: dict[str, Any] = {
        "num_rows": len(dataset),
        "columns": dataset.column_names,
        "image_columns": image_columns,
        "features": {k: str(v) for k, v in dataset.features.items()},
        "class_label_columns": {
            k: v.names for k, v in dataset.features.items() if isinstance(v, ClassLabel)
        },
        "sample_metadata": dataset.select(range(min(sample_rows, len(dataset)))).select_columns(meta_columns).to_list(),
        "value_counts": {},
        "unique_counts": {},
    }
    meta = dataset.select_columns(meta_columns).to_pandas()
    for column in meta.columns:
        nunique = int(meta[column].nunique(dropna=False))
        summary["unique_counts"][column] = nunique
        if nunique <= 20:
            summary["value_counts"][column] = {str(k): int(v) for k, v in meta[column].value_counts(dropna=False).items()}
    if image_columns:
        first = dataset[0][image_columns[0]]
        if isinstance(first, dict):
            summary["image_storage_example"] = {
                "keys": sorted(first.keys()),
                "path": first.get("path"),
                "num_bytes": len(first["bytes"]) if first.get("bytes") else None,
            }
    return summary


def cross_check(values_a: list[Any], values_b: list[Any]) -> dict[str, Any]:
    """Agreement between two columns that should carry the same information."""
    pairs = Counter(zip(map(str, values_a), map(str, values_b)))
    agree = sum(n for (a, b), n in pairs.items() if a.strip().upper() == b.strip().upper())
    total = sum(pairs.values())
    return {"total": total, "agree": agree, "agreement_rate": agree / total if total else None,
            "pair_counts": {f"{a} | {b}": n for (a, b), n in pairs.most_common(20)}}
