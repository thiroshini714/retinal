"""Extract and verify patient identifiers.

OCT2017 files are conventionally named ``<CLASS>-<patient>-<image>.jpeg``. That convention is
*checked* against the actual records, never assumed: every derived ID is compared with the
dataset's own patient field (if any) and its class prefix with the record's label. The verdict
returned by :func:`verify_patient_ids` decides whether patient-level separation may be claimed.
"""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

FILENAME_PATTERN = re.compile(r"(?i)(?:^|[\\/_\s])(CNV|DME|DRUSEN|NORMAL)-(\d+)-(\d+)\.(?:jpe?g|png|tiff?|bmp)$")


def parse_filename(name: Any) -> tuple[str | None, str | None, str | None]:
    """Return (class_prefix, patient_id, image_number) parsed from a filename/path, or Nones."""
    if name is None or (isinstance(name, float) and pd.isna(name)):
        return None, None, None
    text = str(name).strip()
    match = FILENAME_PATTERN.search("/" + text)
    if not match:
        return None, None, None
    return match.group(1).upper(), match.group(2), match.group(3)


def normalise_field_id(value: Any) -> str | None:
    """Normalise a patient ID from a metadata field (strip, drop empty/NaN, drop trailing '.0')."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    if text == "" or text.lower() in {"nan", "none", "null", "unknown"}:
        return None
    if re.fullmatch(r"\d+\.0", text):
        text = text[:-2]
    return text


def verify_patient_ids(manifest: pd.DataFrame) -> dict[str, Any]:
    """Assess whether patient IDs are complete and consistent.

    Expects columns: label, patient_id_field (may be all None), filename_class, filename_patient.
    Adds nothing to the frame; returns a report with ``verified`` and the chosen ``source``.
    """
    n = len(manifest)
    field = manifest["patient_id_field"]
    fname = manifest["filename_patient"]
    report: dict[str, Any] = {"num_records": n}

    report["field_present"] = bool(field.notna().any())
    report["field_coverage"] = float(field.notna().mean()) if n else 0.0
    report["filename_coverage"] = float(fname.notna().mean()) if n else 0.0

    both = field.notna() & fname.notna()
    report["field_vs_filename_compared"] = int(both.sum())
    report["field_vs_filename_agree"] = int((field[both] == fname[both]).sum())

    has_prefix = manifest["filename_class"].notna()
    report["filename_class_compared"] = int(has_prefix.sum())
    report["filename_class_agrees_with_label"] = int(
        (manifest.loc[has_prefix, "filename_class"] == manifest.loc[has_prefix, "label"]).sum()
    )

    reasons: list[str] = []
    if report["field_present"] and report["field_coverage"] == 1.0:
        source = "field"
    elif report["filename_coverage"] == 1.0:
        source = "filename"
        if report["field_present"]:
            reasons.append("patient field is incomplete; filename-derived IDs used instead")
    else:
        source = None
        reasons.append(
            f"no complete patient ID source (field coverage {report['field_coverage']:.4f}, "
            f"filename coverage {report['filename_coverage']:.4f})"
        )

    if report["field_vs_filename_compared"] and report["field_vs_filename_agree"] != report["field_vs_filename_compared"]:
        reasons.append(
            f"patient field disagrees with filename for "
            f"{report['field_vs_filename_compared'] - report['field_vs_filename_agree']} records"
        )
    if report["filename_class_compared"] and report["filename_class_agrees_with_label"] != report["filename_class_compared"]:
        reasons.append(
            f"filename class prefix disagrees with label for "
            f"{report['filename_class_compared'] - report['filename_class_agrees_with_label']} records"
        )

    report["source"] = source
    report["verified"] = source is not None and not reasons
    report["issues"] = reasons
    if source is not None:
        ids = field if source == "field" else fname
        per_patient_classes = manifest.assign(_pid=ids).groupby("_pid")["label"].nunique()
        report["num_patients"] = int(ids.nunique())
        report["patients_with_multiple_classes"] = int((per_patient_classes > 1).sum())
        report["images_per_patient"] = {
            k: float(v) for k, v in ids.value_counts().describe().items()
        }
    return report


def resolve_patient_column(manifest: pd.DataFrame, report: dict[str, Any]) -> pd.Series:
    """Return the patient ID series selected by the verification report (or all-None)."""
    if report.get("source") == "field":
        return manifest["patient_id_field"]
    if report.get("source") == "filename":
        return manifest["filename_patient"]
    return pd.Series([None] * len(manifest), index=manifest.index, dtype=object)
