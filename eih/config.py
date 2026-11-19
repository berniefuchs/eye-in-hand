"""YAML configuration loading."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load a YAML config file (defaults to configs/default.yaml)."""
    p = Path(path) if path is not None else DEFAULT_CONFIG
    with p.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"{p}: top level must be a mapping")
    return cfg


def data_dir(cfg: dict[str, Any]) -> Path:
    """Resolve the (gitignored) data directory relative to the repo root."""
    d = Path(cfg.get("logging", {}).get("data_dir", "data"))
    return d if d.is_absolute() else REPO_ROOT / d
