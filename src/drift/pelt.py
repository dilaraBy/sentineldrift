"""PELT change-point detection via ruptures (per-aspect, CostRank).

Multi-model consensus (Claude, GPT 5.4, Gemini 3.1 Pro, April 2026):
    - Per-aspect (not multivariate) because 72% missingness breaks multivariate
    - CostRank (nonparametric) because sentiment scores are bounded and non-Gaussian
    - Penalty = beta * log(T), tuned on semi-synthetic validation
    - min_size=3 to prevent micro-changepoints
    - Fuse per-aspect detections within ±1 month into product-level events
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import ruptures as rpt


def forward_fill_series(series: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Forward-fill (LOCF) missing values in a masked series.

    Returns (filled_series, filled_mask) where filled_mask is True everywhere
    that has a value (either observed or forward-filled).
    """
    filled = series.copy()
    filled_mask = mask.copy()
    last_val = np.nan
    for i in range(len(filled)):
        if mask[i]:
            last_val = series[i]
        elif not np.isnan(last_val):
            filled[i] = last_val
            filled_mask[i] = True
    return filled, filled_mask


def _extract_observed_blocks(
    series: np.ndarray, mask: np.ndarray, min_length: int = 12
) -> list[tuple[int, np.ndarray]]:
    """Extract contiguous observed blocks from a masked series.

    Returns list of (start_index, block_values) where each block has
    at least min_length observed consecutive months.
    """
    blocks = []
    start = None
    for i in range(len(mask)):
        if mask[i]:
            if start is None:
                start = i
        else:
            if start is not None:
                block = series[start:i]
                if len(block) >= min_length:
                    blocks.append((start, block))
                start = None
    # Handle trailing block
    if start is not None:
        block = series[start:]
        if len(block) >= min_length:
            blocks.append((start, block))
    return blocks


def detect_pelt(
    series: np.ndarray,
    mask: np.ndarray,
    penalty: float | None = None,
    min_size: int = 3,
    beta: float = 2.0,
) -> list[int]:
    """Run PELT on a single product-aspect time series.

    Parameters
    ----------
    series : 1D array of norm_scores.
    mask : 1D boolean array (True = observed month).
    penalty : PELT penalty. If None, uses beta * log(T).
    min_size : Minimum segment length.
    beta : Penalty multiplier when penalty is None.

    Returns
    -------
    List of changepoint indices in the ORIGINAL timeline (0-indexed).
    """
    if len(series) != len(mask):
        raise ValueError("series and mask must have same length")

    # Extract contiguous observed blocks with enough data for PELT to work.
    # min_length ensures each block has at least 2*min_size months
    # (room for at least one changepoint between two valid segments).
    blocks = _extract_observed_blocks(series, mask, min_length=max(min_size * 2, 6))
    changepoints = []

    for start_idx, block in blocks:
        T = len(block)
        # BIC-style penalty: beta * log(T). Scales with series length to
        # prevent over-segmentation on long series.
        pen = penalty if penalty is not None else beta * np.log(T)

        # ruptures requires 2D input; CostRank is nonparametric (no
        # distribution assumption), appropriate for bounded sentiment scores
        signal = block.reshape(-1, 1).astype(np.float64)
        algo = rpt.Pelt(model="rank", min_size=min_size, jump=1).fit(signal)

        try:
            bkps = algo.predict(pen=pen)
        except rpt.exceptions.BadSegmentationParameters:
            continue

        # bkps are 1-indexed endpoints (ruptures convention); the last element
        # is always T (end of signal), so we skip it. Convert back to
        # 0-indexed positions in the original timeline.
        for bp in bkps[:-1]:
            changepoints.append(start_idx + bp)

    return sorted(set(changepoints))


def detect_pelt_product(
    product_df: pd.DataFrame,
    aspects: list[str],
    beta: float = 2.0,
    min_size: int = 3,
    score_col: str = "norm_score",
) -> pd.DataFrame:
    """Run PELT on each aspect for a single product.

    Parameters
    ----------
    product_df : DataFrame with columns [year_month, canonical_aspect, norm_score, aspect_mask].
        Must be for a single parent_asin, sorted by year_month.
    aspects : List of canonical aspect names.
    beta : Penalty multiplier.
    min_size : Minimum segment length.

    Returns
    -------
    DataFrame with columns [year_month, canonical_aspect, is_changepoint].
    """
    months = sorted(product_df["year_month"].unique())
    month_to_idx = {m: i for i, m in enumerate(months)}

    results = []
    for asp in aspects:
        asp_data = product_df[product_df["canonical_aspect"] == asp].sort_values("year_month")
        if len(asp_data) == 0:
            continue

        # Convert from long-format DataFrame to dense arrays for PELT
        # (same pattern as CUSUM — series[t] = score, mask[t] = observed)
        series = np.full(len(months), 0.0)
        mask = np.zeros(len(months), dtype=bool)

        for _, row in asp_data.iterrows():
            idx = month_to_idx.get(row["year_month"])
            if idx is not None:
                val = row.get(score_col, row.get("norm_score"))
                series[idx] = val if pd.notna(val) else 0.0
                mask[idx] = bool(row["aspect_mask"])

        # Run PELT (offline optimal changepoint detection) on this aspect
        cp_indices = detect_pelt(series, mask, beta=beta, min_size=min_size)

        for i, m in enumerate(months):
            results.append({
                "year_month": m,
                "canonical_aspect": asp,
                "is_changepoint": i in cp_indices,
            })

    return pd.DataFrame(results)


def fuse_events(
    detections_df: pd.DataFrame, tolerance: int = 1
) -> pd.DataFrame:
    """Merge per-aspect changepoints within ±tolerance months into product-level events.

    Parameters
    ----------
    detections_df : DataFrame with [year_month, canonical_aspect, is_changepoint].
    tolerance : Months within which to merge changepoints.

    Returns
    -------
    DataFrame with [event_month, aspects_involved, n_aspects].
    """
    cps = detections_df[detections_df["is_changepoint"]].copy()
    if len(cps) == 0:
        return pd.DataFrame(columns=["event_month", "aspects_involved", "n_aspects"])

    # Sort by month
    cps = cps.sort_values("year_month").reset_index(drop=True)
    months = sorted(cps["year_month"].unique())

    # Cluster months within tolerance
    clusters = []
    current_cluster = [months[0]]
    for m in months[1:]:
        # Compute month difference
        prev = current_cluster[-1]
        diff = (m.year - prev.year) * 12 + (m.month - prev.month)
        if diff <= tolerance:
            current_cluster.append(m)
        else:
            clusters.append(current_cluster)
            current_cluster = [m]
    clusters.append(current_cluster)

    events = []
    for cluster_months in clusters:
        cluster_cps = cps[cps["year_month"].isin(cluster_months)]
        aspects = sorted(cluster_cps["canonical_aspect"].unique())
        # Event month = earliest in cluster
        event_month = min(cluster_months)
        events.append({
            "event_month": event_month,
            "aspects_involved": aspects,
            "n_aspects": len(aspects),
        })

    return pd.DataFrame(events)
