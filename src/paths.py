"""Project paths and constants. Import in every notebook and script."""
from pathlib import Path

# Derive project root from this file's location (src/paths.py -> project root)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_RAW = PROJECT_ROOT / "data_raw"
DATA_CLEAN = PROJECT_ROOT / "data_clean"
NOTEBOOKS = PROJECT_ROOT / "notebooks"
FIGURES = PROJECT_ROOT / "figures"
TABLES = PROJECT_ROOT / "tables"
PAPER = PROJECT_ROOT / "paper"

SEED = 20260507
ELECTION_DATE = "2026-04-12"
CAMPAIGN_START = "2025-07-28"
CAMPAIGN_END = "2026-04-17"
