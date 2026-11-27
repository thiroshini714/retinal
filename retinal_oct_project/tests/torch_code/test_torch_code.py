"""PyTorch code-path tests (run in Colab; skipped automatically where PyTorch is absent).

Models here use random or untrained weights and tiny fixture images. They check shapes, wiring,
freezing, checkpoint/resume and Grad-CAM mechanics - they produce no reportable results.
"""

import io

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from PIL import Image  # noqa: E402

from retina_oct.config import load_json, save_json, work_dirs  # noqa: E402
from retina_oct.explainability.gradcam import GradCAM  # noqa: E402
from retina_oct.models.custom_cnn import CustomCNN  # noqa: E402
from retina_oct.models.factory import build_model, count_parameters, gradcam_layer, input_channels  # noqa: E402
from retina_oct.models.transfer import SUPPORTED, TransferNet  # noqa: E402
from retina_oct.preprocessing.dataset import OCTCacheDataset, class_weights, make_loader, select_rows  # noqa: E402
from retina_oct.preprocessing.transforms import build_transforms  # noqa: E402

pytestmark = pytest.mark.torch
STATS = {"mean": 0.45, "std": 0.25}


@pytest.mark.parametrize("activation", ["relu", "leaky_relu", "elu"])
@pytest.mark.parametrize("bn", [True, False])
def test_custom_cnn_output_shape(activation, bn):
    model = CustomCNN(activation=activation, batch_norm=bn, dropout=0.5)
    assert model(torch.randn(2, 1, 224, 224)).shape == (2, 4)


@pytest.mark.parametrize("name", SUPPORTED)
@pytest.mark.parametrize("mode", ["frozen", "finetune"])
def test_transfer_models_head_and_freezing(name, mode):
    model = TransferNet(name, 4, mode, pretrained=False)
    out = model(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 4)
    counts = count_parameters(model)
    head = sum(p.numel() for p in model.head.parameters())
    if mode == "frozen":
        assert counts["trainable"] == head
        model.train()
        bns = [m for m in model.backbone.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
        assert all(not m.training for m in bns)
    else:
        assert counts["trainable"] == counts["total"]


@pytest.mark.parametrize("name,mode", [("custom_cnn", "finetune")] + [(n, m) for n in SUPPORTED for m in ("frozen", "finetune")])
def test_gradcam_heatmap(name, mode):
    params = {"model": name, "mode": mode, "channels": [8, 16, 16, 16], "fc_hidden": 16, "activation": "relu",
              "batch_norm": True, "dropout": 0.0, "pretrained": None}
    model = build_model(params, 4, pretrained=False).eval()
    cam = GradCAM(model, gradcam_layer(params))
    heat, probs = cam(torch.randn(1, input_channels(params), 224, 224))
    cam.remove()
    assert heat.shape == (224, 224) and 0.0 <= heat.min() and heat.max() <= 1.0
    assert probs.shape == (4,) and abs(probs.sum() - 1) < 1e-5


def test_transforms_shapes_and_train_only_augmentation():
    img = (np.arange(64 * 64) % 255).astype(np.uint8).reshape(64, 64)
    assert build_transforms(1, STATS, None, train=False)(img).shape == (1, 64, 64)
    assert build_transforms(3, STATS, None, train=False)(img).shape == (3, 64, 64)
    ev = build_transforms(1, STATS, {"rotation_degrees": 10, "translate": 0.05, "horizontal_flip": True,
                                     "brightness": 0.1, "contrast": 0.1}, train=False)
    assert torch.equal(ev(img), ev(img))  # evaluation transform is deterministic


def test_class_weights_inverse_frequency():
    w = class_weights(np.array([0, 0, 0, 1, 2, 3]), 4)
    assert w[0] < w[1] and abs(float(w.mean()) - 1) < 1e-6
    with pytest.raises(ValueError):
        class_weights(np.array([0, 1, 2]), 4)


def test_dataset_and_loader(fixture_workdir):
    cfg, frame = fixture_workdir
    cache = work_dirs(cfg).cache / "images_32_squash.npy"
    part = select_rows(frame, "train", "tuning_subset")
    assert part["in_tuning_subset"].all() and set(part["split"]) == {"train"}
    ds = OCTCacheDataset(cache, part["row"].to_numpy(), part["label_idx"].to_numpy(), build_transforms(1, STATS, None, False))
    x, y, row = ds[0]
    assert x.shape == (1, 32, 32) and y == part["label_idx"].iloc[0]
    loader = make_loader(cache, part, 3, STATS, None, False, 4, 0)
    xb, yb, _ = next(iter(loader))
    assert xb.shape == (4, 3, 32, 32)


def _tiny_params(epochs, data="tuning_subset", exp_id="cnn_grid__test"):
    return {"model": "custom_cnn", "channels": [4, 8], "fc_hidden": 8, "activation": "relu", "batch_norm": True,
            "dropout": 0.0, "weight_decay": 0.0, "optimizer": "adam", "lr": 1e-3, "batch_size": 8,
            "loss": "weighted_ce", "epochs": epochs, "early_stopping": False,
            "_experiment": {"id": exp_id, "group": "cnn_grid", "data": data, "final": False, "inherited_from": None}}


def test_trainer_checkpoint_and_resume(fixture_workdir):
    from retina_oct.training.trainer import train_experiment

    cfg, frame = fixture_workdir
    cache = work_dirs(cfg).cache / "images_32_squash.npy"
    run_dir = work_dirs(cfg).runs / "cnn_grid__test"
    # simulate a session that stops after 1 of 3 epochs
    first = train_experiment(_tiny_params(1), cfg, frame, cache, run_dir, STATS)
    assert first["state"] == "completed" and (run_dir / "last.pt").exists() and (run_dir / "best.pt").exists()
    summary = load_json(run_dir / "summary.json")
    summary["state"] = "running"
    save_json(summary, run_dir / "summary.json")
    params = load_json(run_dir / "params.json")
    params["epochs"] = 3
    save_json(params, run_dir / "params.json")
    resumed = train_experiment(params, cfg, frame, cache, run_dir, STATS)
    assert resumed["epochs_run"] == 3
    assert load_json(run_dir / "history.json")["epoch"] == [1, 2, 3]
    again = train_experiment(params, cfg, frame, cache, run_dir, STATS)  # completed -> skipped
    assert again["epochs_run"] == 3


def test_test_evaluation_refuses_tuning_runs(fixture_workdir):
    from retina_oct.evaluation.stage import evaluate_on_test

    cfg, _ = fixture_workdir
    with pytest.raises(PermissionError):
        evaluate_on_test(cfg, "cnn_grid__batch_size-32_lr-0.01")


def test_predictor_end_to_end(tmp_path):
    from retina_oct.inference.predictor import Predictor

    params = {"model": "custom_cnn", "channels": [8, 16, 16, 16], "fc_hidden": 16, "activation": "relu",
              "batch_norm": True, "dropout": 0.0}
    model = build_model(params, 4)
    torch.save(model.state_dict(), tmp_path / "best_model.pt")
    save_json({"experiment": "fixture", "class_names": ["CNV", "DME", "DRUSEN", "NORMAL"], "params": params,
               "selection": {"val_macro_f1": 0.0},
               "preprocessing": {"image_size": 64, "resize_mode": "squash", "train_pixel_stats": STATS}},
              tmp_path / "model_card.json")
    predictor = Predictor(tmp_path, device="cpu")
    img = Image.new("L", (512, 496), 90)
    result = predictor.predict(img)
    assert result["label"] in result["probabilities"]
    assert abs(sum(result["probabilities"].values()) - 1) < 1e-5
    gray, heat = predictor.gradcam(img)
    assert gray.shape == heat.shape == (64, 64)
