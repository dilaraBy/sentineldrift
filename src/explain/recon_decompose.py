"""LSTM-AE per-aspect reconstruction error decomposition.

Extracts per-aspect contribution to the anomaly score at detected events.
Used to compare what the model considers anomalous vs. what the aspect
delta ranking identifies as the primary driver.

Design decisions:
    - Decompose the triggering timestep (max masked-mean error over last 3),
      matching the detection scoring in src/drift/lstm_ae.py:score_anomalies
    - Contribution = normalized share of total error (sums to 100%)
    - Agreement metric: Spearman rank correlation + top-k overlap
    - Interpretation rules from multi-model consensus:
        * High |delta| + high contrib = strong confirmation
        * High |delta| + low contrib = shift is "normal" under learned dynamics
        * Low |delta| + high contrib = anomaly driven by shape/volatility, not level
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr


__all__ = [
    "decompose_recon_error",
    "compare_delta_recon",
    "decompose_all_events",
]


# ---------------------------------------------------------------------------
# Per-aspect reconstruction error
# ---------------------------------------------------------------------------

def decompose_recon_error(
    model: nn.Module,
    monthly_df: pd.DataFrame,
    product: str,
    event_month: str | pd.Timestamp,
    aspects: list[str],
    seq_len: int = 6,
    device: str | None = None,
    score_col: str = "norm_score",
) -> pd.DataFrame:
    """Extract per-aspect reconstruction error from LSTM-AE at an event.

    Steps:
    1. Build the input window ending at event_month
    2. Forward pass through model
    3. Compute per-timestep masked mean squared error over last 3 timesteps
    4. Identify the triggering timestep (highest total error, matching
       the detection scoring in score_anomalies)
    5. Decompose THAT timestep's per-aspect errors

    Parameters
    ----------
    model : Trained LSTMAutoencoder (must be in eval mode).
    monthly_df : Timeseries DataFrame with norm_score, aspect_mask columns.
    product : parent_asin.
    event_month : Month of the detected event.
    aspects : Ordered list of canonical aspect names.
    seq_len : Window length (must match model training).
    device : torch device (None = infer from model parameters).
    score_col : Column for normalized scores (default norm_score).

    Returns
    -------
    DataFrame with [canonical_aspect, recon_error, mask, contribution_pct].
    """
    event_month = pd.Timestamp(event_month)
    n_aspects = len(aspects)

    # Filter to product
    pdf = monthly_df[monthly_df["parent_asin"] == product].copy()
    pdf["year_month"] = pd.to_datetime(pdf["year_month"])

    months = sorted(pdf["year_month"].unique())
    if len(months) == 0:
        return _empty_recon_df(aspects)

    # Find the event month index
    month_to_idx = {m: i for i, m in enumerate(months)}

    # Find closest month if exact match doesn't exist (event may have been
    # detected between month boundaries by a detector with finer granularity)
    if event_month in month_to_idx:
        event_idx = month_to_idx[event_month]
    else:
        # Fallback: snap to the nearest month in the product's timeline
        diffs = [abs((m - event_month).days) for m in months]
        event_idx = int(np.argmin(diffs))

    # Build window ending at event month
    window_end = event_idx + 1
    window_start = max(0, window_end - seq_len)

    if window_end - window_start < 1:
        return _empty_recon_df(aspects)

    asp_to_idx = {a: j for j, a in enumerate(aspects)}

    # Build score and mask matrices
    actual_len = window_end - window_start
    score_mat = np.zeros((actual_len, n_aspects), dtype=np.float32)
    mask_mat = np.zeros((actual_len, n_aspects), dtype=np.float32)

    for t_offset, t_abs in enumerate(range(window_start, window_end)):
        m = months[t_abs]
        month_data = pdf[pdf["year_month"] == m]
        for _, row in month_data.iterrows():
            ai = asp_to_idx.get(row["canonical_aspect"])
            if ai is None:
                continue
            val = row.get(score_col, row.get("norm_score"))
            if pd.notna(val) and row["aspect_mask"]:
                score_mat[t_offset, ai] = float(val)
                mask_mat[t_offset, ai] = 1.0

    # Front-pad (not back-pad) to preserve temporal alignment at the end:
    # the last timestep always corresponds to the event month.
    if actual_len < seq_len:
        pad_len = seq_len - actual_len
        score_mat = np.pad(score_mat, ((pad_len, 0), (0, 0)), mode="constant")
        mask_mat = np.pad(mask_mat, ((pad_len, 0), (0, 0)), mode="constant")

    # Build input tensor: [1, seq_len, 18]
    input_tensor = np.concatenate([score_mat, mask_mat], axis=1)  # [seq_len, 18]
    x = torch.tensor(input_tensor, dtype=torch.float32).unsqueeze(0)  # [1, seq_len, 18]

    # Forward pass — use provided device, fall back to model's device.
    # StopIteration can occur for models with no parameters (shouldn't
    # happen in practice, but defensive against custom subclasses).
    if device is not None:
        model_device = torch.device(device)
    else:
        try:
            model_device = next(model.parameters()).device
        except StopIteration:
            model_device = torch.device("cpu")
    x = x.to(model_device)

    model.eval()
    with torch.inference_mode():
        x_hat = model(x)  # [1, seq_len, 9]

    # Match detection scoring: find the triggering timestep among last 3
    n_score_steps = min(3, score_mat.shape[0])
    best_t = -1
    best_total = -1.0
    for t in range(-n_score_steps, 0):
        t_scores = x[0, t, :n_aspects].cpu().numpy()
        t_recon = x_hat[0, t, :].cpu().numpy()
        t_mask = mask_mat[t, :]
        t_err = t_mask * (t_scores - t_recon) ** 2
        n_obs = max(t_mask.sum(), 1.0)
        t_total = t_err.sum() / n_obs  # masked mean error (matches score_anomalies)
        if t_total > best_total:
            best_total = t_total
            best_t = t

    # Decompose the triggering timestep's per-aspect errors
    trigger_scores = x[0, best_t, :n_aspects].cpu().numpy()
    trigger_recon = x_hat[0, best_t, :].cpu().numpy()
    trigger_mask = mask_mat[best_t, :]
    per_aspect_err = trigger_mask * (trigger_scores - trigger_recon) ** 2

    total_err = per_aspect_err.sum()
    if total_err > 0:
        contribution_pct = (per_aspect_err / total_err) * 100.0
    else:
        contribution_pct = np.zeros(n_aspects)

    # Report which timestep offset triggered (0 = last, -1 = second-to-last, etc.)
    trigger_offset = best_t + score_mat.shape[0]  # convert to 0-indexed from start

    return pd.DataFrame({
        "canonical_aspect": aspects,
        "recon_error": per_aspect_err,
        "mask": trigger_mask.astype(bool),
        "contribution_pct": contribution_pct,
    })


def _empty_recon_df(aspects: list[str]) -> pd.DataFrame:
    """Return empty decomposition DataFrame."""
    return pd.DataFrame({
        "canonical_aspect": aspects,
        "recon_error": 0.0,
        "mask": False,
        "contribution_pct": 0.0,
    })


# ---------------------------------------------------------------------------
# Delta vs Recon comparison
# ---------------------------------------------------------------------------

def compare_delta_recon(
    deltas_df: pd.DataFrame,
    recon_df: pd.DataFrame,
    top_k: int = 3,
) -> dict:
    """Compare aspect delta ranking with reconstruction error ranking.

    Uses Spearman rank correlation as the primary agreement metric (on all
    jointly observed aspects) and top-k overlap as a secondary readability
    heuristic. With only 9 aspects, Spearman is more defensible than crude
    set overlap alone. If fewer than 4 aspects are jointly observed, rank
    correlation is not meaningful and we fall back to top-k overlap only.

    Parameters
    ----------
    deltas_df : Output of rank_aspects (must have canonical_aspect, abs_delta).
    recon_df : Output of decompose_recon_error.
    top_k : Number of top aspects to compare.

    Returns
    -------
    Dict with top_k_delta, top_k_recon, overlap, overlap_aspects,
    agreement ("strong"/"partial"/"none"), spearman_rho, spearman_p,
    n_compared, interpretation.
    """
    # Top-k by delta
    delta_sorted = deltas_df.dropna(subset=["abs_delta"]).sort_values(
        "abs_delta", ascending=False
    )
    top_delta = delta_sorted["canonical_aspect"].head(top_k).tolist()

    # Top-k by recon error (only masked aspects)
    recon_observed = recon_df[recon_df["mask"]].sort_values(
        "recon_error", ascending=False
    )
    top_recon = recon_observed["canonical_aspect"].head(top_k).tolist()

    overlap_set = set(top_delta) & set(top_recon)
    overlap = len(overlap_set)

    # Spearman rank correlation on jointly observed aspects
    joint = delta_sorted.merge(
        recon_observed[["canonical_aspect", "recon_error"]],
        on="canonical_aspect",
        how="inner",
    )
    n_compared = len(joint)
    if n_compared >= 4:
        rho, p_val = spearmanr(joint["abs_delta"], joint["recon_error"])
        spearman_rho = round(float(rho), 3)
        spearman_p = round(float(p_val), 4)
    else:
        spearman_rho = None
        spearman_p = None

    # Evaluate agreement: prefer Spearman when available, fall back to top-k
    max_possible = min(len(top_delta), len(top_recon))
    if max_possible == 0:
        agreement = "none"
        interpretation = (
            "No comparison possible: insufficient observed aspects for ranking."
        )
    elif spearman_rho is not None:
        # Use Spearman as primary signal
        if spearman_rho >= 0.5 and overlap / max_possible >= 0.66:
            agreement = "strong"
            interpretation = (
                f"Strong agreement (Spearman rho={spearman_rho}, "
                f"top-{top_k} overlap={overlap}/{max_possible}): "
                f"LSTM-AE anomaly aligns with observed sentiment shift."
            )
        elif spearman_rho >= 0.3 or overlap > 0:
            agreement = "partial"
            interpretation = (
                f"Partial agreement (Spearman rho={spearman_rho}, "
                f"top-{top_k} overlap={overlap}/{max_possible}): "
                f"LSTM-AE detects related but not identical aspect patterns, "
                f"possibly capturing temporal dynamics beyond level shifts."
            )
        else:
            agreement = "none"
            interpretation = (
                f"No agreement (Spearman rho={spearman_rho}, "
                f"top-{top_k} overlap={overlap}/{max_possible}): "
                f"LSTM-AE anomaly is driven by different features than the "
                f"raw sentiment change."
            )
    else:
        # Fall back to top-k overlap only (too few aspects for correlation)
        ratio = overlap / max_possible
        if ratio >= 0.66:
            agreement = "strong"
        elif ratio > 0:
            agreement = "partial"
        else:
            agreement = "none"
        interpretation = (
            f"Top-{top_k} overlap: {overlap}/{max_possible} "
            f"(only {n_compared} aspects jointly observed, "
            f"insufficient for rank correlation)."
        )

    return {
        "top_k_delta": top_delta,
        "top_k_recon": top_recon,
        "overlap": overlap,
        "overlap_aspects": sorted(overlap_set),
        "agreement": agreement,
        "spearman_rho": spearman_rho,
        "spearman_p": spearman_p,
        "n_compared": n_compared,
        "interpretation": interpretation,
    }


# ---------------------------------------------------------------------------
# Batch decomposition
# ---------------------------------------------------------------------------

def decompose_all_events(
    model: nn.Module,
    monthly_df: pd.DataFrame,
    events_df: pd.DataFrame,
    aspects: list[str],
    **kwargs,
) -> pd.DataFrame:
    """Batch decomposition for all events.

    Only processes LSTM-AE events (events_df must have detector column).

    Parameters
    ----------
    model : Trained LSTMAutoencoder.
    monthly_df : Full timeseries DataFrame.
    events_df : Events with [parent_asin, event_month, detector].
    aspects : Canonical aspect list.

    Returns
    -------
    DataFrame with [parent_asin, event_month, detector, canonical_aspect,
        recon_error, mask, contribution_pct].
    """
    all_recon = []

    for _, event in events_df.iterrows():
        # Decompose all detectors' events (not just LSTM-AE) so we can
        # cross-compare what the LSTM-AE considers anomalous at events
        # detected by CUSUM or PELT
        recon_df = decompose_recon_error(
            model=model,
            monthly_df=monthly_df,
            product=event["parent_asin"],
            event_month=event["event_month"],
            aspects=aspects,
            **kwargs,
        )
        recon_df["parent_asin"] = event["parent_asin"]
        recon_df["event_month"] = event["event_month"]
        recon_df["detector"] = event.get("detector", "unknown")
        all_recon.append(recon_df)

    if not all_recon:
        return pd.DataFrame()

    return pd.concat(all_recon, ignore_index=True)
