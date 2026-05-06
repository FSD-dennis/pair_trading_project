"""Configuration loading and validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from pairs_trading.paths import CONFIG_DIR


@dataclass(frozen=True)
class AppConfig:
    seed: int
    data: dict[str, Any]
    portfolio: dict[str, Any]
    screening: dict[str, Any]
    strategy: dict[str, Any]
    ml: dict[str, Any]


def load_config(config_path: Path | None = None) -> AppConfig:
    """Load YAML config."""
    path = config_path or (CONFIG_DIR / "default.yaml")
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    return AppConfig(
        seed=int(raw["seed"]),
        data=dict(raw["data"]),
        portfolio=dict(raw["portfolio"]),
        screening=dict(raw["screening"]),
        strategy=dict(raw["strategy"]),
        ml=dict(raw.get("ml", {})),
    )
