"""Logging setup."""

from __future__ import annotations

import logging
from pathlib import Path

from pairs_trading.paths import LOG_DIR, ensure_directories


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure project logging."""
    ensure_directories()
    logger = logging.getLogger("pairs_trading")
    logger.setLevel(level)
    logger.handlers.clear()

    fmt = logging.Formatter(
        "%(asctime)s - %(levelname)-8s - %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream = logging.StreamHandler()
    stream.setFormatter(fmt)
    logger.addHandler(stream)

    file_handler = logging.FileHandler(LOG_DIR / "run.log", encoding="utf-8")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    return logger
