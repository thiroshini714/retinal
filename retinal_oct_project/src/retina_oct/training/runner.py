"""Run experiments by id or group, skipping finished ones and resuming partial ones."""

from __future__ import annotations

from typing import Any

from ..config import work_dirs
from ..data.manifest import ensure_local_cache
from ..data.stage import load_split_manifest, train_pixel_stats
from ..tuning import registry as reg
from .trainer import train_experiment

GROUP_ORDER = ["cnn_grid", "cnn_activation", "cnn_loss", "cnn_regularisation", "cnn_final", "transfer"]


def run_experiments(config: dict[str, Any], exp_ids: list[str]) -> list[dict[str, Any]]:
    registry = reg.load_registry()
    dirs = work_dirs(config)
    frame = load_split_manifest(config)
    cache_path = ensure_local_cache(config)
    stats = train_pixel_stats(config)
    results = []
    for exp_id in exp_ids:
        exp = reg.get_experiment(registry, exp_id)
        params = reg.resolve_params(registry, exp, dirs.runs)
        results.append(train_experiment(params, config, frame, cache_path, dirs.runs / exp_id, stats))
    return results


def run_group(config: dict[str, Any], group: str) -> list[dict[str, Any]]:
    return run_experiments(config, reg.group_ids(reg.load_registry(), group))


def status_table(config: dict[str, Any]):
    """DataFrame of every experiment and its state - shows what is left after a disconnect."""
    import pandas as pd

    registry = reg.load_registry()
    runs = work_dirs(config).runs
    rows = []
    for exp in reg.expand(registry):
        summary = reg.run_summary(runs, exp["id"]) or {}
        rows.append({
            "id": exp["id"], "group": exp["group"], "data": exp["data"], "final": exp["final"],
            "state": summary.get("state", "pending"),
            "epochs_run": summary.get("epochs_run"),
            "best_val_macro_f1": summary.get("best_val_macro_f1"),
            "best_val_acc": summary.get("best_val_acc"),
        })
    return pd.DataFrame(rows)


def pending_ids(config: dict[str, Any], group: str | None = None) -> list[str]:
    table = status_table(config)
    if group:
        table = table[table["group"] == group]
    return table.loc[table["state"] != "completed", "id"].tolist()
