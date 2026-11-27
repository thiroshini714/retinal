"""Expand configs/experiments.yaml into concrete, individually resumable experiments.

Hyperparameters inherited from an earlier group are resolved from that group's *validation*
results the first time an experiment starts, then frozen in ``runs/<id>/params.json`` so a resumed
run always continues with exactly the same settings.
"""

from __future__ import annotations

import copy
import itertools
from pathlib import Path
from typing import Any

from ..config import DEFAULT_EXPERIMENTS, load_json, load_yaml

NOT_INHERITED = {"epochs"}  # each stage sets its own training length


def _fmt(value: Any) -> str:
    return f"{value:g}" if isinstance(value, float) else str(value)


def load_registry(path: str | Path | None = None) -> dict[str, Any]:
    return load_yaml(path or DEFAULT_EXPERIMENTS)


def expand(registry: dict[str, Any]) -> list[dict[str, Any]]:
    """Return every experiment as {id, group, data, final, inherit_best, overrides, base}."""
    experiments = []
    for group, spec in registry["groups"].items():
        common = {k: v for k, v in spec.items()
                  if k not in {"base", "data", "inherit_best", "grid", "variants", "final"}}
        if "grid" in spec:
            keys = list(spec["grid"].keys())
            combos = itertools.product(*(spec["grid"][k] for k in keys))
            variants = {"_".join(f"{k}-{_fmt(v)}" for k, v in zip(keys, combo)): dict(zip(keys, combo)) for combo in combos}
        else:
            variants = spec["variants"]
        for name, overrides in variants.items():
            experiments.append({
                "id": f"{group}__{name}", "group": group, "base": spec["base"], "data": spec["data"],
                "final": bool(spec.get("final", False)), "inherit_best": spec.get("inherit_best"),
                "overrides": {**common, **overrides},
            })
    return experiments


def get_experiment(registry: dict[str, Any], exp_id: str) -> dict[str, Any]:
    for exp in expand(registry):
        if exp["id"] == exp_id:
            return exp
    raise KeyError(f"Unknown experiment id {exp_id!r}")


def group_ids(registry: dict[str, Any], group: str) -> list[str]:
    ids = [e["id"] for e in expand(registry) if e["group"] == group]
    if not ids:
        raise KeyError(f"Unknown group {group!r}; groups: {list(registry['groups'])}")
    return ids


def run_summary(runs_dir: Path, exp_id: str) -> dict[str, Any] | None:
    path = runs_dir / exp_id / "summary.json"
    return load_json(path) if path.exists() else None


def best_in_group(registry: dict[str, Any], runs_dir: Path, group: str, metric: str = "best_val_macro_f1") -> dict[str, Any]:
    """Best *completed* run of a group by a validation metric. Raises if the group is incomplete."""
    ids = group_ids(registry, group)
    summaries = {i: run_summary(runs_dir, i) for i in ids}
    missing = [i for i, s in summaries.items() if not s or s.get("state") != "completed"]
    if missing:
        raise RuntimeError(f"Group '{group}' is not complete; finish these runs first: {missing}")
    best_id = max(ids, key=lambda i: summaries[i][metric])  # ties -> first in registry order
    return {"id": best_id, "metric": metric, "value": summaries[best_id][metric],
            "params": summaries[best_id]["params"]}


def resolve_params(registry: dict[str, Any], exp: dict[str, Any], runs_dir: Path) -> dict[str, Any]:
    """Frozen params if the run already started; otherwise defaults <- inherited best <- overrides."""
    frozen = runs_dir / exp["id"] / "params.json"
    if frozen.exists():
        return load_json(frozen)
    params = copy.deepcopy(registry["defaults"][exp["base"]])
    inherited_from = None
    if exp["inherit_best"]:
        best = best_in_group(registry, runs_dir, exp["inherit_best"])
        inherited_from = {"group": exp["inherit_best"], "run": best["id"], "metric": best["metric"], "value": best["value"]}
        params.update({k: v for k, v in best["params"].items() if k not in NOT_INHERITED and not k.startswith("_")})
    params.update(exp["overrides"])
    params["_experiment"] = {"id": exp["id"], "group": exp["group"], "data": exp["data"],
                             "final": exp["final"], "inherited_from": inherited_from}
    return params
