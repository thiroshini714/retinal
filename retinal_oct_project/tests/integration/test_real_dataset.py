"""Integration checks against the REAL OCT2017 outputs in the work dir (run in Colab after the
audit/splits stages, and after export for the predictor tests). Skipped when those files are absent.
"""

import os
from pathlib import Path

import numpy as np
import pytest

from retina_oct.config import load_config, load_json, work_dirs

pytestmark = pytest.mark.dataset
CLASSES = ["CNV", "DME", "DRUSEN", "NORMAL"]


@pytest.fixture(scope="module")
def cfg():
    config = load_config()
    if not (Path(config["paths"]["work_dir"]) / "manifest" / "manifest_splits.csv").exists():
        pytest.skip("Real split manifest not found - run the audit and splits stages first")
    return config


@pytest.fixture(scope="module")
def frame(cfg):
    from retina_oct.data.stage import load_split_manifest
    return load_split_manifest(cfg)


def test_labels_are_official_classes(frame):
    assert set(frame["label"]) == set(CLASSES)
    assert (frame["label_idx"] == frame["label"].map(CLASSES.index)).all()


def test_official_test_set_unchanged(frame):
    readable_test = frame[(frame["original_split"] == "test") & frame["readable"]]
    assert (frame["split"] == "test").sum() == len(readable_test)
    assert set(frame.loc[frame["split"] == "test", "original_split"]) == {"test"}


def test_no_original_test_image_in_train_or_val(frame):
    assert not frame.loc[frame["split"].isin(["train", "val"]), "original_split"].eq("test").any()


def test_patient_separation_claim_matches_data(cfg, frame):
    report = load_json(work_dirs(cfg).results / "dataset" / "split_report.json")["post_split_checks"]
    tr = set(frame.loc[frame["split"] == "train", "patient_id"].dropna())
    va = set(frame.loc[frame["split"] == "val", "patient_id"].dropna())
    te = set(frame.loc[frame["split"] == "test", "patient_id"].dropna())
    if report["patient_level_separation_verified"]:
        assert not (tr & va) and not (tr & te) and not (va & te)
    assert report["patients_train_and_test"] == len(tr & te)


def test_tuning_subset_is_training_only(frame):
    assert set(frame.loc[frame["in_tuning_subset"], "split"]) <= {"train"}


def test_cache_matches_manifest(cfg, frame):
    from retina_oct.data.manifest import ensure_local_cache
    cache = np.load(ensure_local_cache(cfg), mmap_mode="r")
    size = cfg["preprocessing"]["image_size"]
    assert cache.shape == (len(frame), size, size)
    readable_rows = frame.loc[frame["readable"], "row"].to_numpy()[:50]
    assert all(cache[r].max() > 0 for r in readable_rows)


def test_predictor_on_real_test_images(cfg, frame):
    pytest.importorskip("torch")
    model_dir = Path(os.environ.get("RETINA_OCT_MODEL_DIR", Path(cfg["paths"]["work_dir"]) / "export"))
    if not (model_dir / "best_model.pt").exists():
        pytest.skip("No exported model yet")
    from retina_oct.data.manifest import ensure_local_cache
    from PIL import Image
    from retina_oct.inference.predictor import Predictor
    predictor = Predictor(model_dir)
    cache = np.load(ensure_local_cache(cfg), mmap_mode="r")
    for _, rec in frame[frame["split"] == "test"].groupby("label").head(1).iterrows():
        result = predictor.predict(Image.fromarray(np.array(cache[int(rec["row"])])))
        assert result["label"] in CLASSES and 0 <= result["confidence"] <= 1
