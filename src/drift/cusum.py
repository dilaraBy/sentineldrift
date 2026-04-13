"""Two-sided CUSUM sequential change-point detection (per-aspect).

Multi-model consensus (Claude, GPT 5.4, Gemini 3.1 Pro, April 2026):
    - Two-sided: track S_plus (positive shift) and S_minus (negative shift)
    - Per-aspect, not multivariate (72% missingness)
    - Missing months: skip update (S_t = S_{t-1})
    - After alarm: reset S to 0, cooldown for N months
    - k=0.5 (allowance), h tuned on validation
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def detect_cusum(
    series: np.ndarray,
    mask: np.ndarray,
    k: float = 0.5,
    h: float = 5.0,
    cooldown: int = 2,
) -> dict:
    """Run two-sided CUSUM on a single product-aspect time series.

    Parameters
    ----------
    series : 1D array of norm_scores.
    mask : 1D boolean array (True = observed).
    k : Allowance (slack) parameter. Half the expected shift size.
    h : Decision threshold. Alarm when S_plus or S_minus exceeds h.
    cooldown : Months to skip after an alarm before monitoring resumes.

    Returns
    -------
    Dict with keys:
        alarm_indices : list[int] — indices where alarms triggered
        S_plus : np.ndarray — positive CUSUM accumulator (for plotting)
        S_minus : np.ndarray — negative CUSUM accumulator (for plotting)
        alarm_directions : list[str] — "positive" or "negative" per alarm
    """
    T = len(series)
    if T != len(mask):
        raise ValueError("series and mask must have same length")

    S_plus = np.zeros(T)
    S_minus = np.zeros(T)
    alarm_indices = []
    alarm_directions = []
    cooldown_remaining = 0

    for t in range(T):
        if cooldown_remaining > 0:
            # In cooldown: carry forward but don't accumulate
            S_plus[t] = 0.0
            S_minus[t] = 0.0
            cooldown_remaining -= 1
            continue

        if not mask[t]:
            # Missing month: carry forward previous state
            S_plus[t] = S_plus[t - 1] if t > 0 else 0.0
            S_minus[t] = S_minus[t - 1] if t > 0 else 0.0
            continue

        x = series[t]

        # Two-sided CUSUM update:
        # S+ accumulates positive deviations above allowance k (detects upward shifts)
        # S- accumulates negative deviations below -k (detects downward shifts)
        # Both reset to 0 via max(0, ...) — never go negative
        s_prev_plus = S_plus[t - 1] if t > 0 else 0.0
        s_prev_minus = S_minus[t - 1] if t > 0 else 0.0

        S_plus[t] = max(0.0, s_prev_plus + x - k)
        S_minus[t] = max(0.0, s_prev_minus - x - k)

        # Alarm: when accumulator exceeds threshold h, flag a changepoint.
        # Reset both accumulators to 0 and enter cooldown to prevent
        # re-alarming on the same event.
        if S_plus[t] > h:
            alarm_indices.append(t)
            alarm_directions.append("positive")
            S_plus[t] = 0.0
            S_minus[t] = 0.0
            cooldown_remaining = cooldown
        elif S_minus[t] > h:
            alarm_indices.append(t)
            alarm_directions.append("negative")
            S_plus[t] = 0.0
            S_minus[t] = 0.0
            cooldown_remaining = cooldown

    return {
        "alarm_indices": alarm_indices,
        "S_plus": S_plus,
        "S_minus": S_minus,
        "alarm_directions": alarm_directions,
    }


def detect_cusum_product(
    product_df: pd.DataFrame,
    aspects: list[str],
    k: float = 0.5,
    h: float = 5.0,
    cooldown: int = 2,
    score_col: str = "norm_score",
) -> pd.DataFrame:
    """Run two-sided CUSUM on each aspect for a single product.

    Parameters
    ----------
    product_df : DataFrame with [year_month, canonical_aspect, norm_score, aspect_mask].
    aspects : List of canonical aspect names.

    Returns
    -------
    DataFrame with [year_month, canonical_aspect, is_changepoint, direction].
    """
    months = sorted(product_df["year_month"].unique())
    month_to_idx = {m: i for i, m in enumerate(months)}

    results = []
    for asp in aspects:
        asp_data = product_df[product_df["canonical_aspect"] == asp].sort_values("year_month")
        if len(asp_data) == 0:
            continue

        # Convert from long-format DataFrame to dense arrays for CUSUM:
        # series[t] = normalized score at month t, mask[t] = True if observed
        series = np.full(len(months), 0.0)
        mask = np.zeros(len(months), dtype=bool)

        for _, row in asp_data.iterrows():
            idx = month_to_idx.get(row["year_month"])
            if idx is not None:
                val = row.get(score_col, row.get("norm_score"))
                series[idx] = val if pd.notna(val) else 0.0
                mask[idx] = bool(row["aspect_mask"])

        # Run two-sided CUSUM on this aspect's time series
        cusum_result = detect_cusum(series, mask, k=k, h=h, cooldown=cooldown)

        # Map alarm indices to directions for the output DataFrame
        alarm_set = set(cusum_result["alarm_indices"])
        dir_map = dict(zip(cusum_result["alarm_indices"], cusum_result["alarm_directions"]))

        for i, m in enumerate(months):
            results.append({
                "year_month": m,
                "canonical_aspect": asp,
                "is_changepoint": i in alarm_set,
                "direction": dir_map.get(i, None),
            })

    return pd.DataFrame(results)


def fuse_events(
    detections_df: pd.DataFrame, tolerance: int = 1
) -> pd.DataFrame:
    """Merge per-aspect CUSUM alarms within ±tolerance months into product-level events.

    Returns DataFrame with [event_month, aspects_involved, n_aspects, directions].
    """
    cps = detections_df[detections_df["is_changepoint"]].copy()
    if len(cps) == 0:
        return pd.DataFrame(columns=["event_month", "aspects_involved", "n_aspects", "directions"])

    cps = cps.sort_values("year_month").reset_index(drop=True)
    months = sorted(cps["year_month"].unique())

    # Cluster nearby per-aspect alarms into product-level events:
    # alarms within ±tolerance months are merged into one event
    clusters = []
    current_cluster = [months[0]]
    for m in months[1:]:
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
        directions = sorted(cluster_cps["direction"].dropna().unique())
        events.append({
            "event_month": min(cluster_months),
            "aspects_involved": aspects,
            "n_aspects": len(aspects),
            "directions": directions,
        })

    return pd.DataFrame(events)
