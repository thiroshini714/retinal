"""Unit tests: experiment registry, metrics, upload validation, NumPy experiment wiring and reporting guards."""

import io

import numpy as np
import pytest
from PIL import Image

from retina_oct.config import save_json
from retina_oct.evaluation.metrics import compute_metrics, top_confusions
from retina_oct.inference.predictor import InvalidImageError, validate_upload
from retina_oct.tuning import registry as reg

CLASSES = ["CNV", "DME", "DRUSEN", "NORMAL"]


# ---------------------------------------------------------------- registry
def test_registry_contains_every_required_experiment():
    exps = reg.expand(reg.load_registry())
    groups = {}
    for e in exps:
        groups.setdefault(e["group"], []).append(e)
    assert len(groups["cnn_grid"]) == 9
    assert {e["overrides"]["activation"] for e in groups["cnn_activation"]} == {"relu", "leaky_relu", "elu"}
    assert {e["overrides"]["loss"] for e in groups["cnn_loss"]} == {"ce", "weighted_ce", "label_smoothing"}
    assert len(groups["cnn_regularisation"]) == 6
    models_modes = {(e["overrides"]["model"], e["overrides"]["mode"]) for e in groups["transfer"]}
    assert models_modes == {(m, mode) for m in ("resnet18", "vgg16", "mobilenet_v2", "densenet121")
                            for mode in ("frozen", "finetune")}
    finals = {e["id"] for e in exps if e["final"]}
    assert len(finals) == 9 and all(e["data"] == "full_train" for e in exps if e["final"])
    assert all(e["data"] == "tuning_subset" for e in exps if not e["final"])


def test_ids_are_unique():
    ids = [e["id"] for e in reg.expand(reg.load_registry())]
    assert len(ids) == len(set(ids))


def test_inheritance_requires_completed_group(tmp_path):
    registry = reg.load_registry()
    exp = reg.get_experiment(registry, "cnn_activation__activation-relu")
    with pytest.raises(RuntimeError, match="not complete"):
        reg.resolve_params(registry, exp, tmp_path)


def test_inheritance_uses_best_validation_run(tmp_path):
    registry = reg.load_registry()
    for i, exp_id in enumerate(reg.group_ids(registry, "cnn_grid")):
        params = reg.resolve_params(registry, reg.get_experiment(registry, exp_id), tmp_path)
        save_json({"state": "completed", "best_val_macro_f1": 0.5 + (0.3 if i == 4 else 0), "params": params},
                  tmp_path / exp_id / "summary.json")
    best_id = reg.group_ids(registry, "cnn_grid")[4]
    resolved = reg.resolve_params(registry, reg.get_experiment(registry, "cnn_activation__activation-elu"), tmp_path)
    best = reg.run_summary(tmp_path, best_id)["params"]
    assert resolved["batch_size"] == best["batch_size"] and resolved["lr"] == best["lr"]
    assert resolved["activation"] == "elu"
    assert resolved["_experiment"]["inherited_from"]["run"] == best_id


def test_frozen_params_win_on_resume(tmp_path):
    registry = reg.load_registry()
    exp = reg.get_experiment(registry, "transfer__resnet18_frozen")
    save_json({"frozen": True}, tmp_path / exp["id"] / "params.json")
    assert reg.resolve_params(registry, exp, tmp_path) == {"frozen": True}


# ---------------------------------------------------------------- metrics
def test_metrics_perfect_and_confused():
    y = np.array([0, 1, 2, 3, 0, 1, 2, 3])
    m = compute_metrics(y, y, CLASSES, np.eye(4)[y])
    assert m["accuracy"] == 1.0 and m["macro_f1"] == 1.0 and m["macro_roc_auc_ovr"] == 1.0
    pred = y.copy()
    pred[0] = 1
    m = compute_metrics(y, pred, CLASSES)
    assert m["accuracy"] == pytest.approx(7 / 8)
    assert m["confusion_matrix"][0][1] == 1
    assert m["per_class"]["CNV"]["recall"] == pytest.approx(0.5)
    assert top_confusions(m["confusion_matrix"], CLASSES)[0] == {"true": "CNV", "predicted": "DME", "count": 1}


def test_metrics_missing_class_does_not_crash():
    m = compute_metrics(np.array([0, 0, 1]), np.array([0, 1, 1]), CLASSES, np.full((3, 4), 0.25))
    assert m["per_class"]["NORMAL"]["support"] == 0
    assert "macro_roc_auc_ovr" not in m


# ---------------------------------------------------------------- upload validation
def _img_bytes(fmt="PNG", size=(300, 200), mode="L", color=100):
    buf = io.BytesIO()
    Image.new(mode, size, color).save(buf, format=fmt)
    return buf.getvalue()


def test_valid_grayscale_upload():
    v = validate_upload(_img_bytes(), "scan.png")
    assert v.image.size == (300, 200) and not v.warnings


@pytest.mark.parametrize("data,name,msg", [
    (b"", "a.png", "empty"),
    (b"not an image", "a.png", "could not be read"),
    (_img_bytes(), "a.gif", "Unsupported"),
    (_img_bytes(size=(20, 20)), "a.png", "too small"),
])
def test_invalid_uploads(data, name, msg):
    with pytest.raises(InvalidImageError, match=msg):
        validate_upload(data, name)


def test_colour_image_warns():
    v = validate_upload(_img_bytes(mode="RGB", color=(255, 0, 0)), "photo.jpg".replace("jpg", "png"))
    assert v.warnings


# ---------------------------------------------------------------- numpy experiment wiring
def test_numpy_experiment_pipeline_runs(fixture_workdir):
    from retina_oct.numpy_nn.experiment import run_numpy_experiments
    from retina_oct.config import work_dirs

    cfg, frame = fixture_workdir
    cfg["numpy_nn"].update({"input_size": 8, "samples_per_class_train": 4, "samples_per_class_val": 2,
                            "hidden_sizes": [8], "epochs": 2, "batch_size": 8})
    cache = np.load(work_dirs(cfg).cache / "images_32_squash.npy", mmap_mode="r")
    res = run_numpy_experiments(cfg, frame, cache)
    assert res["gradient_check"]["passed"]
    assert set(res["activation_comparison"]) == {"relu", "sigmoid", "tanh"}
    assert res["data"]["train_class_counts"] == {c: 4 for c in CLASSES}
    assert (work_dirs(cfg).figures / "numpy_nn" / "activations.png").exists()


# ---------------------------------------------------------------- reporting guard
def test_report_refuses_without_results(base_config, tmp_path):
    from retina_oct.reporting.build import ResultsMissing, build_all
    with pytest.raises(ResultsMissing):
        build_all(base_config, allow_partial=False, out_dir=tmp_path / "docs")


def test_partial_report_marks_everything_pending(base_config, tmp_path):
    from docx import Document

    from retina_oct.reporting.build import build_all
    docx_path, pptx_path = build_all(base_config, allow_partial=True, out_dir=tmp_path / "docs")
    text = "\n".join(p.text for p in Document(docx_path).paragraphs)
    assert "[PENDING]" in text and pptx_path.exists()
