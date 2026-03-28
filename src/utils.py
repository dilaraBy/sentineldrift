"""Shared helpers, constants, and paths."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_RAW       = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_TIMESERIES = ROOT / "data" / "timeseries"
MODELS_DIR     = ROOT / "models"
RESULTS_DIR    = ROOT / "results"
DASHBOARD_DATA = ROOT / "dashboard" / "data"
