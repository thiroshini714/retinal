"""Shared fixtures.

Test categories (see README "Testing"):
  tests/unit     code-correctness tests with tiny fixtures - no dataset, no PyTorch required
  tests/torch_code    model/trainer/Grad-CAM/predictor code paths - need PyTorch, use random weights, never real results
  tests/integration  integration checks against the REAL OCT2017 manifest/cache/export - run in Colab after the pipeline
None of these are model-training experiments; experiments are run by main.py / the notebook.
"""

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

CLASSES = ["CNV", "DME", "DRUSEN", "NORMAL"]


@pytest.fixture
def base_config(tmp_path):
    with open(ROOT / "configs" / "config.yaml") as handle:
        cfg = yaml.safe_load(handle)
    cfg = copy.deepcopy(cfg)
    cfg["paths"]["work_dir"] = str(tmp_path / "work")
    cfg["paths"]["local_cache_dir"] = ""
    cfg["training"]["num_workers"] = 0
    cfg["training"]["mixed_precision"] = False
    return cfg


@pytest.fixture
def fixture_workdir(base_config):
    """A tiny split manifest + cache in a temp work dir. Pixel content is a fixture pattern, not OCT data."""
    from retina_oct.config import save_json, work_dirs

    size = 32
    base_config["preprocessing"]["image_size"] = size
    dirs = work_dirs(base_config)
    rng = np.random.default_rng(0)
    rows = []
    for i in range(48):
        label = CLASSES[i % 4]
        split = "test" if i >= 40 else ("val" if i >= 32 else "train")
        rows.append({"row": i, "label": label, "label_idx": i % 4, "split": split, "original_split": split,
                     "readable": True, "patient_id": str(i // 2), "md5": f"h{i}", "in_tuning_subset": i < 16})
    frame = pd.DataFrame(rows)
    frame.to_csv(dirs.manifest / "manifest_splits.csv", index=False)
    cache = np.lib.format.open_memmap(dirs.cache / f"images_{size}_squash.npy", mode="w+", dtype=np.uint8,
                                      shape=(len(frame), size, size))
    for i in range(len(frame)):
        cache[i] = (rng.random((size, size)) * 60 + (i % 4) * 60).astype(np.uint8)  # class-dependent brightness
    cache.flush()
    save_json({"train_pixel_stats": {"mean": 0.45, "std": 0.25, "num_images": 32}},
              dirs.results_sub("dataset") / "split_report.json")
    return base_config, frame
