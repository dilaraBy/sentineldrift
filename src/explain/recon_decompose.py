"""LSTM-AE per-aspect reconstruction error decomposition.

Extracts per-aspect contribution to the anomaly score at detected events.
Used to compare what the model considers anomalous vs. what the aspect
delta ranking identifies as the primary driver.

Design decisions:
    - Use last-timestep error (aligns with event month)
    - Contribution = normalized share of total error (sums to 100%)
    - Agreement metric: simple top-k overlap count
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
    3. Compute per-aspect squared error: err[a] = mask[a] * (x[a] - x_hat[a])^2
    4. Use LAST timestep errors (aligned with event month)

    Note: LSTM-AE anomaly scoring uses max error over last 3 timesteps, but
    this decomposition uses only the last timestep. Suitable for identifying
    the primary driver but may miss aspects that peaked earlier in the window.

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

    # Find closest month if exact match doesn't exist
    if event_month in month_to_idx:
        event_idx = month_to_idx[event_month]
    else:
        # Find nearest month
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

    # Pad to seq_len if needed (front-pad with zeros)
    if actual_len < seq_len:
        pad_len = seq_len - actual_len
        score_mat = np.pad(score_mat, ((pad_len, 0), (0, 0)), mode="constant")
        mask_mat = np.pad(mask_mat, ((pad_len, 0), (0, 0)), mode="constant")

    # Build input tensor: [1, seq_len, 18]
    input_tensor = np.concatenate([score_mat, mask_mat], axis=1)  # [seq_len, 18]
    x = torch.tensor(input_tensor, dtype=torch.float32).unsqueeze(0)  # [1, seq_len, 18]

    # Forward pass — use provided device, fall back to model's device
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

    # Extract last timestep
    x_scores = x[0, -1, :n_aspects].cpu().numpy()     # [9] original scores
    x_hat_scores = x_hat[0, -1, :].cpu().numpy()       # [9] reconstructed
    last_mask = mask_mat[-1, :]                         # [9] mask at last step

    # Per-aspect squared error (masked)
    per_aspect_err = last_mask * (x_scores - x_hat_scores) ** 2  # [9]

    total_err = per_aspect_err.sum()
    if total_err > 0:
        contribution_pct = (per_aspect_err / total_err) * 100.0
    else:
        contribution_pct = np.zeros(n_aspects)

    return pd.DataFrame({
        "canonical_aspect": aspects,
        "recon_error": per_aspect_err,
        "mask": last_mask.astype(bool),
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

    Parameters
    ----------
    deltas_df : Output of rank_aspects (must have canonical_aspect, abs_delta).
    recon_df : Output of decompose_recon_error.
    top_k : Number of top aspects to compare.

    Returns
    -------
    Dict with top_k_delta, top_k_recon, overlap, overlap_aspects,
    agreement ("strong"/"partial"/"none"), interpretation.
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

    # Evaluate agreement as ratio of actual possible overlap
    max_possible = min(len(top_delta), len(top_recon))
    if max_possible == 0:
        agreement = "none"
        interpretation = (
            "No comparison possible: insufficient observed aspects for ranking."
        )
    else:
        ratio = overlap / max_possible
        if ratio >= 0.66:
            agreement = "strong"
            interpretation = (
                f"Strong agreement: {overlap}/{max_possible} top aspects overlap between "
                f"sentiment delta and LSTM-AE reconstruction error. The model's "
                f"anomaly detection aligns with the observed sentiment shift."
            )
        elif ratio > 0:
            agreement = "partial"
            interpretation = (
                f"Partial agreement: {overlap}/{max_possible} top aspects overlap. The LSTM-AE "
                f"may be detecting anomalies in temporal pattern (shape/volatility) "
                f"rather than just level shifts."
            )
        else:
            agreement = "none"
            interpretation = (
                f"No agreement: the top-{top_k} aspects differ entirely between "
                f"delta ranking and LSTM-AE error. The model's anomaly is driven "
                f"by different features than the raw sentiment change, suggesting "
                f"it captures temporal dynamics not visible in simple deltas."
            )

    return {
        "top_k_delta": top_delta,
        "top_k_recon": top_recon,
        "overlap": overlap,
        "overlap_aspects": sorted(overlap_set),
        "agreement": agreement,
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
        # Only decompose LSTM-AE events (recon error is meaningful only for this detector)
        # But also do it for other detectors for comparison purposes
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
