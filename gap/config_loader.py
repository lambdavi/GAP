"""Merge benchmark yaml configs with shared architecture defaults."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml

_SHARED_ARCH_PATH = Path(__file__).resolve().parent / "configs" / "shared_architecture.yaml"


def load_merged_config(config_path: Path) -> Dict[str, Any]:
    """Load benchmark config overlaid on gap/configs/shared_architecture.yaml."""
    with open(_SHARED_ARCH_PATH) as f:
        shared = yaml.safe_load(f) or {}
    with open(config_path) as f:
        local = yaml.safe_load(f) or {}
    merged = {**shared, **local}
    return merged
