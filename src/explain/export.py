"""Export explainability results as JSON/parquet for dashboard and analysis.

Builds structured per-product results and exports to:
- results/explainability/ (parquets + JSON per product)
- dashboard/data/explainability.json (React app bundle)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..utils import RESULTS_DIR, DASHBOARD_DATA


__all__ = [
    "build_product_result",
    "export_results",
]


class _NpEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy/pandas types.

    Type checks are ordered carefully: pd.NaT and pd.NA must be checked
    FIRST because they can pass isinstance checks for other types (e.g.
    pd.NaT is a NaTType that has isoformat()).
    """
    def default(self, obj):
        # pd.NaT / pd.NA → null (must check first — see class docstring)
        if obj is pd.NaT or (hasattr(pd, "NA") and obj is pd.NA):
            return None
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            if np.isnan(obj) or np.isinf(obj):
                return None
            return round(float(obj), 6)
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, pd.Timestamp):
            return str(obj.date())
        if isinstance(obj, pd.Period):
            return str(obj)
        if hasattr(obj, "isoformat"):
            return obj.isoformat()
        return super().default(obj)


# ---------------------------------------------------------------------------
# Per-product result builder
# ---------------------------------------------------------------------------

def build_product_result(
    product: str,
    product_name: str,
    events_df: pd.DataFrame,
    deltas_df: pd.DataFrame,
    recon_df: pd.DataFrame | None,
    quotes_df: pd.DataFrame | None,
    monthly_df: pd.DataFrame,
    aspects: list[str],
    comparisons: dict | None = None,
) -> dict:
    """Build structured analysis result for a single product.

    Parameters
    ----------
    product : parent_asin.
    product_name : Human-readable product name.
    events_df : Detected events for this product.
    deltas_df : All aspect deltas for this product's events.
    recon_df : LSTM-AE reconstruction decomposition (optional).
    quotes_df : Review quotes (optional).
    monthly_df : Full timeseries for timeline data.
    aspects : Canonical aspect list.
    comparisons : Dict of delta-vs-recon comparison results per event.

    Returns
    -------
    Structured dict ready for JSON serialization.
    """
    # Build events list
    events = []
    prod_events = events_df[events_df["parent_asin"] == product] if "parent_asin" in events_df.columns else events_df

    for _, event_row in prod_events.iterrows():
        em = str(pd.Timestamp(event_row["event_month"]).date())
        detector = event_row.get("detector", "unknown")

        # Normalize event month to Period for matching — avoids mismatches
        # between Timestamp("2023-06-01") and string "2023-06-01"
        em_period = pd.Timestamp(em).to_period("M")
        if not deltas_df.empty:
            event_deltas = deltas_df[
                (deltas_df["parent_asin"] == product)
                & (pd.to_datetime(deltas_df["event_month"]).dt.to_period("M") == em_period)
            ]
        else:
            event_deltas = pd.DataFrame()

        # Select top-5 aspects by absolute sentiment delta (largest shift first)
        top_aspects_list = []
        if not event_deltas.empty:
            sorted_deltas = event_deltas.sort_values("abs_delta", ascending=False)
            for _, d in sorted_deltas.head(5).iterrows():
                entry = {
                    "aspect": d["canonical_aspect"],
                    "delta": d["delta"],
                    "direction": d.get("direction", "unknown"),
                    "confidence": d["confidence"],
                }
                # Cross-reference with LSTM-AE reconstruction error to show
                # whether the model's anomaly aligns with the sentiment shift
                if recon_df is not None and not recon_df.empty:
                    recon_match = recon_df[
                        (recon_df["parent_asin"] == product)
                        & (pd.to_datetime(recon_df["event_month"]).dt.to_period("M") == em_period)
                        & (recon_df["canonical_aspect"] == d["canonical_aspect"])
                    ]
                    if not recon_match.empty:
                        entry["recon_contrib"] = recon_match.iloc[0]["contribution_pct"]
                top_aspects_list.append(entry)

        # Full reconstruction breakdown: ALL aspects with recon contribution for
        # this event, sorted by contribution desc. Fixes the data-integrity issue
        # where aspects with high recon error but low sentiment delta would be
        # dropped from the UI because they weren't in the top-5 delta.
        recon_breakdown: list[dict] = []
        if recon_df is not None and not recon_df.empty:
            event_recon = recon_df[
                (recon_df["parent_asin"] == product)
                & (pd.to_datetime(recon_df["event_month"]).dt.to_period("M") == em_period)
            ].sort_values("contribution_pct", ascending=False)
            for _, r in event_recon.iterrows():
                recon_breakdown.append({
                    "aspect": r["canonical_aspect"],
                    "contribution_pct": r["contribution_pct"],
                })

        # Get quotes for this event
        event_quotes = []
        if quotes_df is not None and not quotes_df.empty:
            eq = quotes_df[
                (quotes_df["parent_asin"] == product)
                & (quotes_df["event_month"] == em)
            ]
            for _, q in eq.iterrows():
                event_quotes.append({
                    "text": q["review_text_snippet"],
                    "aspect": q["canonical_aspect"],
                    "sentiment": q["sentiment_score"],
                    "stars": q["stars"],
                    "month": q["review_month"],
                })

        # Agreement info
        agreement = "N/A"
        if comparisons and em in comparisons:
            agreement = comparisons[em].get("agreement", "N/A")

        events.append({
            "event_month": em,
            "detector": detector,
            "top_aspects": top_aspects_list,
            "recon_breakdown": recon_breakdown,
            "agreement": agreement,
            "quotes": event_quotes,
        })

    # Build timeline: one entry per month with observed aspect scores.
    # Only includes cells where aspect_mask=True (observed data), so the
    # dashboard can distinguish "no data" from "score = 0".
    prod_monthly = monthly_df[monthly_df["parent_asin"] == product].copy()
    prod_monthly["year_month"] = pd.to_datetime(prod_monthly["year_month"])
    timeline = []

    for m in sorted(prod_monthly["year_month"].unique()):
        month_data = prod_monthly[prod_monthly["year_month"] == m]
        aspect_scores = {}
        for _, row in month_data.iterrows():
            asp = row["canonical_aspect"]
            if row["aspect_mask"] and pd.notna(row["raw_mean_sentiment"]):
                aspect_scores[asp] = row["raw_mean_sentiment"]
        timeline.append({
            "month": str(m.date()),
            "aspects": aspect_scores,
        })

    # Action items: aspects with notable deterioration (delta < -0.1).
    # Ordered by severity so the dashboard shows the most urgent issues first.
    action_items = []
    if not deltas_df.empty:
        prod_deltas = deltas_df[deltas_df["parent_asin"] == product]
        # For each aspect, find the event with the worst (most negative) delta
        for asp in aspects:
            asp_deltas = prod_deltas[prod_deltas["canonical_aspect"] == asp]
            if asp_deltas.empty:
                continue
            delta_vals = pd.to_numeric(asp_deltas["delta"], errors="coerce")
            min_val = delta_vals.min()
            if pd.isna(min_val) or min_val >= 0:
                continue
            worst = asp_deltas.loc[delta_vals.idxmin()]
            if pd.notna(worst["delta"]) and worst["delta"] < -0.1:
                action_items.append({
                    "aspect": asp,
                    "severity": abs(worst["delta"]),
                    "direction": "deterioration",
                    "evidence_strength": worst["confidence"],
                })

    action_items.sort(key=lambda x: x["severity"], reverse=True)

    return {
        "parent_asin": product,
        "product_name": product_name,
        "n_events": len(events),
        "events": events,
        "timeline": timeline,
        "action_items": action_items[:5],
    }


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

def export_results(
    all_results: list[dict],
    deltas_df: pd.DataFrame,
    events_df: pd.DataFrame,
    recon_df: pd.DataFrame | None = None,
    output_dir: str | Path | None = None,
    dashboard_dir: str | Path | None = None,
) -> dict[str, Path]:
    """Save explainability results to disk.

    Outputs:
    - results/explainability/product_{asin}.json per product
    - results/explainability/summary.json (cross-product synthesis)
    - results/explainability/detection_events.parquet
    - results/explainability/aspect_deltas.parquet
    - dashboard/data/explainability.json (React bundle)

    Returns dict of output paths.
    """
    output_dir = Path(output_dir) if output_dir else RESULTS_DIR / "explainability"
    dashboard_dir = Path(dashboard_dir) if dashboard_dir else DASHBOARD_DATA

    output_dir.mkdir(parents=True, exist_ok=True)
    dashboard_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "figures").mkdir(exist_ok=True)

    paths = {}

    # Per-product JSON
    for result in all_results:
        asin = result["parent_asin"]
        path = output_dir / f"product_{asin}.json"
        path.write_text(json.dumps(result, indent=2, cls=_NpEncoder), encoding="utf-8")
        paths[f"product_{asin}"] = path

    # Summary JSON
    summary = {
        "n_products": len(all_results),
        "products": [
            {
                "parent_asin": r["parent_asin"],
                "product_name": r["product_name"],
                "n_events": r["n_events"],
                "top_action": r["action_items"][0] if r["action_items"] else None,
            }
            for r in all_results
        ],
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, cls=_NpEncoder), encoding="utf-8")
    paths["summary"] = summary_path

    # Detection events parquet
    if not events_df.empty:
        events_path = output_dir / "detection_events.parquet"
        events_df.to_parquet(events_path, index=False)
        paths["detection_events"] = events_path

    # Aspect deltas parquet
    if not deltas_df.empty:
        deltas_path = output_dir / "aspect_deltas.parquet"
        deltas_df.to_parquet(deltas_path, index=False)
        paths["aspect_deltas"] = deltas_path

    # Recon errors parquet
    if recon_df is not None and not recon_df.empty:
        recon_path = output_dir / "recon_errors.parquet"
        recon_df.to_parquet(recon_path, index=False)
        paths["recon_errors"] = recon_path

    # Dashboard JSON bundle: structured for the React app to consume
    # without any server-side processing (pre-computed results)
    dashboard_bundle = {
        "products": all_results,
        "summary": summary,
    }
    dash_path = dashboard_dir / "explainability.json"
    dash_path.write_text(json.dumps(dashboard_bundle, indent=2, cls=_NpEncoder), encoding="utf-8")
    paths["dashboard"] = dash_path

    return paths
