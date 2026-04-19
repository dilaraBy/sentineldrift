"""Bootstrap helper: makes each phase notebook self-contained.

Per the WM9B7 AIDL assessment FAQ (updated 15 Apr 2026): "notebooks must run
end-to-end without local data files." Each phase notebook depends on outputs of
the previous phase. If those outputs are missing, this helper re-executes the
required upstream notebooks via ``nbclient`` so the current notebook can proceed
without manual intervention.

Usage (top of any notebook 01-04):

    from src.bootstrap import ensure_inputs
    ensure_inputs(for_phase="02_aggregation")

Set ``SENTINELDRIFT_SKIP_BOOTSTRAP=1`` in the environment to bypass (useful
during interactive development when the team member knows the inputs exist).
"""
from __future__ import annotations

import os
import time
from pathlib import Path

from .utils import DATA_PROCESSED, DATA_TIMESERIES, MODELS_DIR, ROOT


# Phase output contracts: files a phase must produce. A downstream phase can
# assume all upstream-phase outputs exist. Keep in sync with
# SENTINELDRIFT_PROJECT_DIRECTION.md "Data Pipeline Contract".
PHASE_OUTPUTS: dict[str, list[Path]] = {
    "00_eda": [
        DATA_PROCESSED / "smartphone_reviews_clean.parquet",
        DATA_PROCESSED / "product_density.csv",
        DATA_PROCESSED / "drift_scores.csv",
        DATA_PROCESSED / "case_study_asins.txt",
        DATA_PROCESSED / "review_scaffold.parquet",
    ],
    "01_absa": [
        DATA_PROCESSED / "review_aspect_sentiment.parquet",
    ],
    "02_aggregation": [
        DATA_TIMESERIES / "aspect_sentiment_monthly.parquet",
        DATA_TIMESERIES / "star_rating_monthly.parquet",
    ],
    "03_drift_detection": [
        MODELS_DIR / "drift" / "lstm_ae" / "best_lstm_ae.pt",
        ROOT / "results" / "drift" / "metrics.json",
    ],
    "04_explainability": [],
}

PHASE_ORDER: list[str] = [
    "00_eda",
    "01_absa",
    "02_aggregation",
    "03_drift_detection",
    "04_explainability",
]


def _missing(phase: str) -> list[Path]:
    return [p for p in PHASE_OUTPUTS.get(phase, []) if not p.exists()]


def _run_notebook(phase: str, timeout: int = 3600) -> None:
    """Execute ``notebooks/{phase}.ipynb`` in-place using nbclient."""
    import nbformat
    from nbclient import NotebookClient

    nb_path = ROOT / "notebooks" / f"{phase}.ipynb"
    if not nb_path.exists():
        raise FileNotFoundError(f"Expected upstream notebook at {nb_path}")

    print(f"[bootstrap] executing {phase}.ipynb (this can take several minutes)\u2026", flush=True)
    t0 = time.time()
    nb = nbformat.read(nb_path, as_version=4)
    client = NotebookClient(
        nb,
        timeout=timeout,
        kernel_name="python3",
        resources={"metadata": {"path": str(nb_path.parent)}},
    )
    client.execute()
    dt = time.time() - t0
    print(f"[bootstrap] finished {phase}.ipynb in {dt:.1f}s", flush=True)


def ensure_inputs(for_phase: str) -> None:
    """Ensure every upstream phase's output files exist before ``for_phase`` runs.

    If a required file is missing, re-execute the phase that produces it.
    Respects ``SENTINELDRIFT_SKIP_BOOTSTRAP=1`` to bypass.
    """
    if os.environ.get("SENTINELDRIFT_SKIP_BOOTSTRAP") == "1":
        print("[bootstrap] skipped (SENTINELDRIFT_SKIP_BOOTSTRAP=1)", flush=True)
        return

    if for_phase not in PHASE_ORDER:
        raise ValueError(
            f"Unknown phase {for_phase!r}. Valid: {PHASE_ORDER}"
        )

    target_idx = PHASE_ORDER.index(for_phase)
    upstream = PHASE_ORDER[:target_idx]

    for phase in upstream:
        missing = _missing(phase)
        if not missing:
            continue
        print(
            f"[bootstrap] {phase} outputs missing: "
            + ", ".join(str(p.relative_to(ROOT)) for p in missing),
            flush=True,
        )
        _run_notebook(phase)

    print(f"[bootstrap] ready to run {for_phase}.ipynb", flush=True)
