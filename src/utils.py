"""Shared helpers, constants, and paths.

All paths are derived from the project root (two levels up from this file:
src/utils.py -> src/ -> project root).
"""
from pathlib import Path

# Project root: resolved absolute path to the sentineldrift/ directory
ROOT = Path(__file__).resolve().parents[1]

DATA_RAW       = ROOT / "data" / "raw"          # Original Amazon reviews (not committed)
DATA_PROCESSED = ROOT / "data" / "processed"     # Cleaned, deduplicated reviews
DATA_TIMESERIES = ROOT / "data" / "timeseries"   # Monthly aggregated CSVs per product
MODELS_DIR     = ROOT / "models"                 # Trained model checkpoints
RESULTS_DIR    = ROOT / "results"                # Output predictions, metrics, figures
DASHBOARD_DATA = ROOT / "dashboard" / "data"     # Pre-computed JSON for React dashboard
