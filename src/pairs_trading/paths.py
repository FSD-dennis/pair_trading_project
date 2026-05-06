"""Safe project paths.

This module intentionally uses pathlib.Path and project-relative folders.
It avoids printing or hard-coding your real machine directory.
"""

from __future__ import annotations

from pathlib import Path


def project_root() -> Path:
    """Return the project root by walking up from this file."""
    return Path(__file__).resolve().parents[2]


ROOT = project_root()
CONFIG_DIR = ROOT / "configs"
DATA_DIR = ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
OUTPUT_DIR = ROOT / "outputs"
SCREEN_DIR = OUTPUT_DIR / "screens"
RESULTS_DIR = OUTPUT_DIR / "results"
PLOTS_DIR = OUTPUT_DIR / "plots"
REPORT_DIR = OUTPUT_DIR / "report"
LOG_DIR = ROOT / "logs"


def ensure_directories() -> None:
    """Create all standard runtime folders."""
    for path in [
        DATA_DIR,
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        OUTPUT_DIR,
        SCREEN_DIR,
        RESULTS_DIR,
        PLOTS_DIR,
        REPORT_DIR,
        LOG_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)


def safe_display_path(path: Path) -> str:
    """Show a path relative to project root when possible."""
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return path.name
