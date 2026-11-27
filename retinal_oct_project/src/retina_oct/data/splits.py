"""Train / validation / test assignment and the patient-leakage audit.

Rules enforced here:
* The official test set (original split == "test") is never modified, subsampled or re-labelled.
* Validation data is carved only from the original training split, grouped by patient.
* Overlap between original train and test is always measured and reported. What to do about it is
  an explicit, recorded decision (``splits.overlap_policy``), never a silent removal.
* Patient-level separation is claimed only when patient IDs passed verification.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

VALID_POLICIES = {"report_only", "exclude_from_train"}


class LeakageDecisionRequired(RuntimeError):
    """Raised when train/test overlap exists and no overlap policy has been chosen."""


class PatientIdsUnverified(RuntimeError):
    """Raised when patient IDs are unverified and image-level splitting was not explicitly allowed."""


def audit_overlap(manifest: pd.DataFrame, patient_verified: bool) -> dict[str, Any]:
    """Measure patient and exact-duplicate overlap between original train(+val) and test."""
    usable = manifest[manifest["readable"].astype(bool)]
    train = usable[usable["original_split"].isin(["train", "val"])]
    test = usable[usable["original_split"] == "test"]
    report: dict[str, Any] = {"patient_ids_verified": bool(patient_verified)}

    if usable["patient_id"].notna().all():
        train_p, test_p = set(train["patient_id"]), set(test["patient_id"])
        shared = train_p & test_p
        report.update({
            "train_patients": len(train_p), "test_patients": len(test_p),
            "shared_patients": len(shared),
            "train_images_of_shared_patients": int(train["patient_id"].isin(shared).sum()),
            "test_images_of_shared_patients": int(test["patient_id"].isin(shared).sum()),
            "shared_by_test_class": {
                k: int(v) for k, v in test[test["patient_id"].isin(shared)].groupby("label")["patient_id"].nunique().items()
            },
            "shared_patient_ids_sample": sorted(shared)[:50],
        })
    else:
        report["shared_patients"] = None
        report["note"] = "Patient IDs unavailable for some records; patient overlap could not be measured."

    shared_md5 = set(train["md5"]) & set(test["md5"])
    report["exact_duplicate_images_across_train_test"] = len(shared_md5)
    report["train_images_duplicating_test_images"] = int(train["md5"].isin(shared_md5).sum())
    return report


def _stratified_group_fold(frame: pd.DataFrame, n_splits: int, seed: int, grouped: bool) -> np.ndarray:
    """Boolean mask selecting one fold (~1/n_splits of rows), stratified by label, grouped by patient."""
    n_splits = max(2, int(n_splits))
    labels = frame["label"].to_numpy()
    if grouped:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        _, fold_idx = next(splitter.split(frame, labels, groups=frame["patient_id"].to_numpy()))
    else:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        _, fold_idx = next(splitter.split(frame, labels))
    mask = np.zeros(len(frame), dtype=bool)
    mask[fold_idx] = True
    return mask


def assign_splits(manifest: pd.DataFrame, config: dict[str, Any], patient_report: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    cfg = config["splits"]
    policy = cfg["overlap_policy"]
    verified = bool(patient_report.get("verified"))
    frame = manifest.copy()
    frame["split"] = "unassigned"
    frame["exclusion_reason"] = ""

    unreadable = ~frame["readable"].astype(bool)
    frame.loc[unreadable, ["split", "exclusion_reason"]] = ["excluded", "unreadable image"]

    # Original 'val' (present in some OCT2017 releases) belongs to the training side; it is pooled
    # with original train before the patient-grouped validation split. Recorded in the report.
    original_val = int(((frame["original_split"] == "val") & ~unreadable).sum())

    is_test = (frame["original_split"] == "test") & ~unreadable
    frame.loc[is_test, "split"] = "test"
    pool = (frame["original_split"].isin(["train", "val"])) & ~unreadable

    audit = audit_overlap(frame, verified)
    has_overlap = bool(audit.get("shared_patients")) or audit["train_images_duplicating_test_images"] > 0
    if has_overlap and policy not in VALID_POLICIES:
        raise LeakageDecisionRequired(
            "Original train and test share patients and/or identical images:\n"
            f"  shared patients: {audit.get('shared_patients')}, train images affected: "
            f"{audit.get('train_images_of_shared_patients')}, identical images: "
            f"{audit['exact_duplicate_images_across_train_test']}.\n"
            "The official test set will not be modified. Set splits.overlap_policy to "
            "'exclude_from_train' (drop those patients'/images' TRAINING records - recommended for an "
            "honest test estimate) or 'report_only' (keep them; test metrics must then be reported as "
            "possibly optimistic)."
        )

    if has_overlap and policy == "exclude_from_train":
        test_patients = set(frame.loc[is_test, "patient_id"].dropna())
        test_md5 = set(frame.loc[is_test, "md5"])
        by_patient = pool & frame["patient_id"].isin(test_patients)
        by_hash = pool & frame["md5"].isin(test_md5) & ~by_patient
        frame.loc[by_patient, ["split", "exclusion_reason"]] = ["excluded", "patient also in official test set"]
        frame.loc[by_hash, ["split", "exclusion_reason"]] = ["excluded", "identical to an official test image"]
        pool &= ~(by_patient | by_hash)

    if not verified and not cfg.get("allow_unverified_patient_split", False):
        raise PatientIdsUnverified(
            "Patient IDs did not pass verification: " + "; ".join(patient_report.get("issues", []))
            + ". A patient-level split cannot be guaranteed. Fix the patient column or set "
            "splits.allow_unverified_patient_split: true (reports will then state the limitation)."
        )

    pool_frame = frame[pool]
    n_splits = round(1 / float(cfg["val_fraction"]))
    val_mask = _stratified_group_fold(pool_frame, n_splits, int(cfg["seed"]), grouped=verified)
    frame.loc[pool_frame.index[val_mask], "split"] = "val"
    frame.loc[pool_frame.index[~val_mask], "split"] = "train"

    report = {
        "overlap_audit_before_policy": audit,
        "overlap_policy": policy if has_overlap else "not needed (no overlap found)",
        "original_val_images_pooled_into_training_side": original_val,
        "validation_method": "StratifiedGroupKFold by patient" if verified else "StratifiedKFold by image (patient IDs NOT verified)",
        "val_fraction_target": float(cfg["val_fraction"]),
        "split_counts": {k: int(v) for k, v in frame["split"].value_counts().items()},
        "split_by_class": {
            s: {k: int(v) for k, v in g["label"].value_counts().sort_index().items()}
            for s, g in frame[frame["split"] != "excluded"].groupby("split")
        },
        "exclusions": {k: int(v) for k, v in frame.loc[frame["split"] == "excluded", "exclusion_reason"].value_counts().items()},
        "official_test_images": int(is_test.sum()),
    }
    report["post_split_checks"] = verify_separation(frame, verified)
    return frame, report


def verify_separation(frame: pd.DataFrame, verified: bool) -> dict[str, Any]:
    """Recompute overlaps on the final assignment. Claims are made only from these numbers."""
    def patients(name: str) -> set:
        return set(frame.loc[frame["split"] == name, "patient_id"].dropna())

    def hashes(name: str) -> set:
        return set(frame.loc[frame["split"] == name, "md5"].dropna())

    tr, va, te = patients("train"), patients("val"), patients("test")
    checks = {
        "patients_train_and_val": len(tr & va),
        "patients_train_and_test": len(tr & te),
        "patients_val_and_test": len(va & te),
        "identical_images_train_and_test": len(hashes("train") & hashes("test")),
        "identical_images_val_and_test": len(hashes("val") & hashes("test")),
        "identical_images_train_and_val": len(hashes("train") & hashes("val")),
    }
    patient_clean = verified and checks["patients_train_and_val"] == checks["patients_train_and_test"] == checks["patients_val_and_test"] == 0
    checks["patient_level_separation_verified"] = bool(patient_clean)
    checks["statement"] = (
        "Patient-level separation verified: no patient appears in more than one of train/val/test."
        if patient_clean else
        "Patient-level separation is NOT verified for this split - see the counts above and the overlap policy."
    )
    return checks


def make_tuning_subset(frame: pd.DataFrame, config: dict[str, Any], patient_verified: bool) -> tuple[pd.Series, dict[str, Any]]:
    """Patient-grouped, class-stratified subset of the *training* split for preliminary tuning."""
    cfg = config["tuning"]
    train = frame[frame["split"] == "train"]
    mask = _stratified_group_fold(train, round(1 / float(cfg["subset_fraction"])), int(cfg["subset_seed"]), patient_verified)
    in_subset = pd.Series(False, index=frame.index)
    in_subset.loc[train.index[mask]] = True
    sub = train[mask]
    report = {
        "sampling_method": ("StratifiedGroupKFold (one fold) over the training split, grouped by patient, stratified by class"
                            if patient_verified else "StratifiedKFold (one fold) over the training split, by image"),
        "target_fraction": float(cfg["subset_fraction"]), "seed": int(cfg["subset_seed"]),
        "subset_images": int(len(sub)), "full_train_images": int(len(train)),
        "actual_fraction": float(len(sub) / len(train)) if len(train) else None,
        "subset_class_counts": {k: int(v) for k, v in sub["label"].value_counts().sort_index().items()},
        "subset_class_percent": {k: float(v) for k, v in (sub["label"].value_counts(normalize=True).sort_index() * 100).items()},
        "full_train_class_percent": {k: float(v) for k, v in (train["label"].value_counts(normalize=True).sort_index() * 100).items()},
        "subset_patients": int(sub["patient_id"].nunique()) if patient_verified else None,
        "validation_set": "the same patient-grouped validation split used by all experiments (no test data)",
    }
    return in_subset, report
