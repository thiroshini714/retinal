"""Unit tests for schema resolution, patient-ID parsing/verification, integrity and split logic.

Small hand-written manifests and in-memory images are fixtures that exercise the code paths;
none of them is used as, or mistaken for, OCT2017 data.
"""

import io

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from retina_oct.data import schema
from retina_oct.data.integrity import duplicate_summary, inspect_image_bytes
from retina_oct.data.patient_ids import normalise_field_id, parse_filename, verify_patient_ids
from retina_oct.data.splits import (LeakageDecisionRequired, PatientIdsUnverified, assign_splits,
                                    audit_overlap, make_tuning_subset)
from retina_oct.data.statistics import dataset_statistics, pixel_mean_std
from retina_oct.preprocessing.resize import to_grayscale_square

CLASSES = ["CNV", "DME", "DRUSEN", "NORMAL"]


# ---------------------------------------------------------------- schema
def test_pick_column_auto_and_explicit():
    cols = ["image", "Diagnosis", "split"]
    assert schema.pick_column(cols, "auto", schema.LABEL_CANDIDATES, True, "label") == "Diagnosis"
    assert schema.pick_column(cols, "split", schema.SPLIT_CANDIDATES, True, "split") == "split"
    assert schema.pick_column(cols, "auto", schema.PATIENT_CANDIDATES, False, "patient") is None
    with pytest.raises(schema.SchemaError):
        schema.pick_column(cols, "auto", schema.PATIENT_CANDIDATES, True, "patient")
    with pytest.raises(schema.SchemaError):
        schema.pick_column(cols, "missing", schema.LABEL_CANDIDATES, True, "label")


def test_normalise_label_classlabel_and_string():
    assert schema.normalise_label(2, CLASSES, CLASSES) == "DRUSEN"
    assert schema.normalise_label(" normal ", None, CLASSES) == "NORMAL"
    with pytest.raises(schema.SchemaError):
        schema.normalise_label("AMD", None, CLASSES)


def test_normalise_split():
    assert schema.normalise_split("Training") == "train"
    assert schema.normalise_split("TEST") == "test"
    with pytest.raises(schema.SchemaError):
        schema.normalise_split("holdout")


# ---------------------------------------------------------------- patient ids
@pytest.mark.parametrize("name,expected", [
    ("CNV-1016042-1.jpeg", ("CNV", "1016042", "1")),
    ("train/DRUSEN/DRUSEN-9894035-2.jpeg", ("DRUSEN", "9894035", "2")),
    ("normal-123-45.JPG", ("NORMAL", "123", "45")),
    ("random.png", (None, None, None)),
    (None, (None, None, None)),
])
def test_parse_filename(name, expected):
    assert parse_filename(name) == expected


def test_normalise_field_id():
    assert normalise_field_id(123.0) is not None
    assert normalise_field_id("123.0") == "123"
    assert normalise_field_id("") is None
    assert normalise_field_id(float("nan")) is None


def _fixture_manifest(field=None):
    rows = []
    for i, (label, pid, split) in enumerate([
        ("CNV", "1", "train"), ("CNV", "1", "train"), ("DME", "2", "train"), ("DRUSEN", "3", "train"),
        ("NORMAL", "4", "train"), ("CNV", "5", "test"), ("NORMAL", "4", "test"),
    ]):
        rows.append({"row": i, "label": label, "original_split": split, "readable": True,
                     "filename_class": label, "filename_patient": pid, "patient_id_field": None,
                     "patient_id": pid, "md5": f"h{i}"})
    frame = pd.DataFrame(rows)
    if field is not None:
        frame["patient_id_field"] = field
    return frame


def test_verify_patient_ids_filename_source():
    report = verify_patient_ids(_fixture_manifest())
    assert report["source"] == "filename" and report["verified"]


def test_verify_patient_ids_flags_disagreement():
    report = verify_patient_ids(_fixture_manifest(field=["1", "1", "2", "3", "4", "5", "99"]))
    assert report["source"] == "field"
    assert not report["verified"]
    assert any("disagrees" in issue for issue in report["issues"])


def test_verify_patient_ids_incomplete():
    frame = _fixture_manifest()
    frame.loc[0, "filename_patient"] = None
    report = verify_patient_ids(frame)
    assert report["source"] is None and not report["verified"]


# ---------------------------------------------------------------- integrity
def _png_bytes(mode="L", size=(40, 30)):
    buf = io.BytesIO()
    Image.new(mode, size, 128).save(buf, format="PNG")
    return buf.getvalue()


def test_inspect_readable_image():
    info, image = inspect_image_bytes(_png_bytes())
    assert info["readable"] and info["width"] == 40 and info["height"] == 30 and info["format"] == "PNG"
    assert image is not None


def test_inspect_corrupt_and_missing():
    info, image = inspect_image_bytes(_png_bytes()[:30])
    assert not info["readable"] and info["error"] and image is None
    info, _ = inspect_image_bytes(None)
    assert not info["readable"]


def test_duplicate_summary_cross_split():
    frame = _fixture_manifest()
    frame.loc[6, "md5"] = "h4"  # identical bytes in train and test
    summary = duplicate_summary(frame)
    assert summary["duplicate_groups"] == 1 and summary["groups_spanning_original_splits"] == 1


# ---------------------------------------------------------------- resize
@pytest.mark.parametrize("mode", ["squash", "pad"])
def test_resize_shape_and_dtype(mode):
    out = to_grayscale_square(Image.new("RGB", (512, 496), (10, 20, 30)), 224, mode)
    assert out.shape == (224, 224) and out.dtype == np.uint8


def test_resize_rejects_unknown_mode():
    with pytest.raises(ValueError):
        to_grayscale_square(Image.new("L", (10, 10)), 8, "crop")


# ---------------------------------------------------------------- splits
def _config(policy="undecided", allow=False):
    return {"splits": {"seed": 0, "val_fraction": 0.5, "overlap_policy": policy,
                       "allow_unverified_patient_split": allow},
            "tuning": {"subset_fraction": 0.5, "subset_seed": 0}}


def _bigger_manifest():
    rows, i = [], 0
    for pid in range(40):
        label = CLASSES[pid % 4]
        split = "test" if pid >= 32 else "train"
        for _ in range(3):
            rows.append({"row": i, "label": label, "original_split": split, "readable": True,
                         "patient_id": str(pid), "md5": f"h{i}"})
            i += 1
    return pd.DataFrame(rows)


def test_audit_detects_shared_patient():
    audit = audit_overlap(_fixture_manifest(), True)
    assert audit["shared_patients"] == 1
    assert audit["train_images_of_shared_patients"] == 1


def test_overlap_requires_decision():
    frame = _bigger_manifest()
    frame.loc[frame.index[-1], "patient_id"] = "0"  # a test image from training patient 0
    with pytest.raises(LeakageDecisionRequired):
        assign_splits(frame, _config(), {"verified": True})


def test_exclude_policy_keeps_test_untouched():
    frame = _bigger_manifest()
    frame.loc[frame.index[-1], "patient_id"] = "0"
    out, report = assign_splits(frame, _config("exclude_from_train"), {"verified": True})
    assert (out["split"] == "test").sum() == (frame["original_split"] == "test").sum()
    assert report["exclusions"]["patient also in official test set"] == 3
    assert report["post_split_checks"]["patient_level_separation_verified"]


def test_report_only_policy_flags_not_verified():
    frame = _bigger_manifest()
    frame.loc[frame.index[-1], "patient_id"] = "0"
    _, report = assign_splits(frame, _config("report_only"), {"verified": True})
    assert not report["post_split_checks"]["patient_level_separation_verified"]


def test_clean_split_is_patient_grouped():
    out, report = assign_splits(_bigger_manifest(), _config(), {"verified": True})
    tr = set(out.loc[out["split"] == "train", "patient_id"])
    va = set(out.loc[out["split"] == "val", "patient_id"])
    assert tr and va and not (tr & va)
    assert report["post_split_checks"]["patient_level_separation_verified"]


def test_unverified_patients_stop_unless_allowed():
    with pytest.raises(PatientIdsUnverified):
        assign_splits(_bigger_manifest(), _config(), {"verified": False, "issues": ["x"]})
    _, report = assign_splits(_bigger_manifest(), _config(allow=True), {"verified": False})
    assert not report["post_split_checks"]["patient_level_separation_verified"]


def test_unreadable_images_are_excluded_and_counted():
    frame = _bigger_manifest()
    frame.loc[0, "readable"] = False
    out, report = assign_splits(frame, _config(), {"verified": True})
    assert out.loc[0, "split"] == "excluded"
    assert report["exclusions"]["unreadable image"] == 1


def test_tuning_subset_only_from_train():
    out, _ = assign_splits(_bigger_manifest(), _config(), {"verified": True})
    mask, report = make_tuning_subset(out, _config(), True)
    assert set(out.loc[mask, "split"]) == {"train"}
    assert report["subset_images"] == int(mask.sum())


# ---------------------------------------------------------------- statistics
def test_statistics_counts():
    frame = _fixture_manifest()
    frame["format"], frame["mode"], frame["width"], frame["height"], frame["num_bytes"] = "JPEG", "L", 512, 496, 1000
    frame["error"], frame["pixel_md5"] = None, frame["md5"]
    stats = dataset_statistics(frame, CLASSES)
    assert stats["total_records"] == 7 and stats["class_counts"]["CNV"] == 3
    assert sum(stats["class_percent"].values()) == pytest.approx(100.0)


def test_pixel_mean_std():
    cache = np.stack([np.zeros((4, 4), np.uint8), np.full((4, 4), 255, np.uint8)])
    stats = pixel_mean_std(cache, np.array([0, 1]))
    assert stats["mean"] == pytest.approx(0.5) and stats["std"] == pytest.approx(0.5)
