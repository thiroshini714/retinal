"""Configuration loading and the canonical on-disk layout of the working directory."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "config.yaml"
DEFAULT_EXPERIMENTS = PROJECT_ROOT / "configs" / "experiments.yaml"


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the main config and apply the RETINA_OCT_WORK_DIR override if set."""
    config = load_yaml(path or DEFAULT_CONFIG)
    override = os.environ.get("RETINA_OCT_WORK_DIR")
    if override:
        config["paths"]["work_dir"] = override
    return config


@dataclass(frozen=True)
class WorkDirs:
    """All locations derived from ``paths.work_dir``. Creating it creates the folders."""

    root: Path

    @property
    def manifest(self) -> Path:
        return self.root / "manifest"

    @property
    def cache(self) -> Path:
        return self.root / "cache"

    @property
    def runs(self) -> Path:
        return self.root / "runs"

    @property
    def results(self) -> Path:
        return self.root / "results"

    @property
    def figures(self) -> Path:
        return self.results / "figures"

    def ensure(self) -> "WorkDirs":
        for folder in (self.manifest, self.cache, self.runs, self.results, self.figures):
            folder.mkdir(parents=True, exist_ok=True)
        return self

    def results_sub(self, name: str) -> Path:
        path = self.results / name
        path.mkdir(parents=True, exist_ok=True)
        return path


def work_dirs(config: dict[str, Any]) -> WorkDirs:
    return WorkDirs(Path(config["paths"]["work_dir"])).ensure()


def save_json(data: Any, path: str | Path) -> None:
    """Write JSON atomically (temp file + rename) so an interrupted Colab cell never leaves half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, default=_json_default)
    os.replace(tmp, path)


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _json_default(value: Any) -> Any:
    # numpy scalars / arrays and Paths are common in results dictionaries
    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except (ValueError, TypeError):
            pass
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serialisable")
