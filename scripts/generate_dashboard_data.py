"""Generate explainability.json and alerts.json for new case study products.

Runs CUSUM, PELT, and LSTM-AE on the selected ASINs, computes aspect deltas,
selects review quotes, and exports dashboard-ready JSON files.

Usage:
    python scripts/generate_dashboard_data.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# Add project root to path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.drift.cusum import detect_cusum_product, fuse_events as cusum_fuse
from src.drift.pelt import detect_pelt_product, fuse_events as pelt_fuse
from src.drift.lstm_ae import (
    LSTMAutoencoder, SentimentWindowDataset, score_anomalies,
)
from src.explain.aspect_delta import compute_event_delta, rank_aspects
from src.explain.recon_decompose import decompose_recon_error, compare_delta_recon
from src.explain.review_evidence import select_quotes
from src.explain.export import build_product_result, _NpEncoder

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

NEW_PRODUCTS = {
    "B097M74GSR": "Apple iPhone 11",
    "B086RM3DQS": "Apple iPhone 8",
    "B09JJCXC2M": "Samsung Galaxy S10e",
    "B07H8PXT7K": "Samsung Galaxy Note 9",
    "B07RWPFQLM": "Google Pixel 3a",
}

ASPECTS = [
    "audio", "battery", "build", "camera", "charging",
    "connectivity", "display", "performance", "software",
]

# Detector hyperparams (matching Phase 3 notebook)
CUSUM_K = 0.5
CUSUM_H = 5.0
CUSUM_COOLDOWN = 2
PELT_BETA = 2.0
PELT_MIN_SIZE = 3
LSTM_SEQ_LEN = 6

DASHBOARD_OUT = ROOT / "dashboard" / "react" / "public" / "data"
RESULTS_OUT = ROOT / "results" / "explainability"

# ---------------------------------------------------------------------------
# Detector runner (replicates notebook Cell 4: run_detectors)
# ---------------------------------------------------------------------------

def run_detectors(
    asin: str,
    monthly_df: pd.DataFrame,
    model: LSTMAutoencoder,
    device: str,
) -> pd.DataFrame:
    """Run CUSUM, PELT, and LSTM-AE on a single product. Returns events_df."""
    prod_df = monthly_df[monthly_df["parent_asin"] == asin].copy()
    if prod_df.empty:
        return pd.DataFrame(columns=["parent_asin", "event_month", "detector"])

    events = []

    # --- CUSUM ---
    cusum_det = detect_cusum_product(prod_df, ASPECTS, k=CUSUM_K, h=CUSUM_H, cooldown=CUSUM_COOLDOWN)
    cusum_fused = cusum_fuse(cusum_det)
    for _, row in cusum_fused.iterrows():
        events.append({
            "parent_asin": asin,
            "event_month": row["event_month"],
            "detector": "CUSUM",
        })

    # --- PELT ---
    pelt_det = detect_pelt_product(prod_df, ASPECTS, beta=PELT_BETA, min_size=PELT_MIN_SIZE)
    pelt_fused = pelt_fuse(pelt_det)
    for _, row in pelt_fused.iterrows():
        events.append({
            "parent_asin": asin,
            "event_month": row["event_month"],
            "detector": "PELT",
        })

    # --- LSTM-AE ---
    dataset = SentimentWindowDataset(
        {asin: prod_df}, ASPECTS, seq_len=LSTM_SEQ_LEN, stride=1,
    )
    if len(dataset) > 0:
        ae_scores = score_anomalies(model, dataset, device=device)
        anomalies = ae_scores[ae_scores["is_anomaly"]].sort_values("last_month")

        # Fuse consecutive LSTM-AE anomalies (gap <= 2 months = same event)
        if len(anomalies) > 0:
            ae_months = sorted(anomalies["last_month"].unique())
            clusters = [[ae_months[0]]]
            for m in ae_months[1:]:
                prev = clusters[-1][-1]
                gap = (m.year - prev.year) * 12 + (m.month - prev.month)
                if gap <= 2:
                    clusters[-1].append(m)
                else:
                    clusters.append([m])
            for cluster in clusters:
                events.append({
                    "parent_asin": asin,
                    "event_month": cluster[0],
                    "detector": "LSTM-AE",
                })

    return pd.DataFrame(events)


# ---------------------------------------------------------------------------
# Analyze one product (replicates notebook Cell 19: analyze_product)
# ---------------------------------------------------------------------------

def analyze_product(
    asin: str,
    name: str,
    events_df: pd.DataFrame,
    monthly_df: pd.DataFrame,
    reviews_df: pd.DataFrame,
    absa_df: pd.DataFrame,
    scaffold_df: pd.DataFrame,
    model: LSTMAutoencoder,
    device: str,
) -> tuple[dict | None, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Analyze a single product: deltas, recon decomposition, quotes."""
    prod_events = events_df[events_df["parent_asin"] == asin]
    if prod_events.empty:
        print(f"  {name}: no events detected, skipping")
        return None, pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    # Deduplicate event months across detectors
    unique_months = sorted(prod_events["event_month"].unique())
    print(f"  {name}: {len(prod_events)} raw events -> {len(unique_months)} unique months")

    all_deltas = []
    all_recon = []
    all_quotes = []
    comparisons = {}

    for ev_month in unique_months:
        # Aspect deltas
        deltas = rank_aspects(
            compute_event_delta(monthly_df, asin, ev_month, ASPECTS, window=3)
        )
        deltas["parent_asin"] = asin
        deltas["event_month"] = ev_month
        all_deltas.append(deltas)

        # LSTM-AE reconstruction decomposition
        recon = decompose_recon_error(
            model, monthly_df, asin, ev_month, ASPECTS,
            seq_len=LSTM_SEQ_LEN, device=device,
        )
        recon["parent_asin"] = asin
        recon["event_month"] = ev_month
        all_recon.append(recon)

        # Delta vs recon agreement
        comparison = compare_delta_recon(deltas, recon)
        comparisons[str(pd.Timestamp(ev_month).date())] = comparison

        # Review quotes
        top_aspects = deltas.head(3)["canonical_aspect"].tolist()
        asp_delta_dict = dict(zip(deltas["canonical_aspect"], deltas["delta"]))
        quotes = select_quotes(
            reviews_df, absa_df, scaffold_df, asin, ev_month,
            top_aspects, window=3, n_quotes=6, aspect_deltas=asp_delta_dict,
        )
        if not quotes.empty:
            all_quotes.append(quotes)

    all_deltas_df = pd.concat(all_deltas, ignore_index=True) if all_deltas else pd.DataFrame()
    all_recon_df = pd.concat(all_recon, ignore_index=True) if all_recon else pd.DataFrame()
    all_quotes_df = pd.concat(all_quotes, ignore_index=True) if all_quotes else pd.DataFrame()

    result = build_product_result(
        product=asin,
        product_name=name,
        events_df=prod_events,
        deltas_df=all_deltas_df,
        recon_df=all_recon_df,
        quotes_df=all_quotes_df,
        monthly_df=monthly_df,
        aspects=ASPECTS,
        comparisons=comparisons,
    )

    return result, all_deltas_df, all_recon_df, all_quotes_df


# ---------------------------------------------------------------------------
# Alert classification (CRITICAL / ALERT / WATCH)
# ---------------------------------------------------------------------------

def classify_alerts(
    events_df: pd.DataFrame,
    all_deltas: pd.DataFrame,
    monthly_df: pd.DataFrame,
    product_names: dict[str, str],
) -> dict:
    """Build alerts.json with severity classification."""
    alerts = []
    portfolio = []

    for asin, name in product_names.items():
        prod_events = events_df[events_df["parent_asin"] == asin]
        if prod_events.empty:
            continue

        # Get CUSUM and LSTM-AE event months
        cusum_months = set()
        lstm_months = set()
        for _, ev in prod_events.iterrows():
            m = pd.Timestamp(ev["event_month"])
            ym = f"{m.year}-{m.month:02d}"
            if ev["detector"] == "CUSUM":
                cusum_months.add(ym)
            elif ev["detector"] == "LSTM-AE":
                lstm_months.add(ym)

        # Build per-month alert states
        all_months = set()
        for _, ev in prod_events.iterrows():
            m = pd.Timestamp(ev["event_month"])
            all_months.add(f"{m.year}-{m.month:02d}")

        product_alerts = []
        for ym in sorted(all_months):
            # Check if CUSUM and LSTM-AE both fire within +/-1 month
            ym_ts = pd.Timestamp(ym + "-01")
            nearby_months = set()
            for offset in [-1, 0, 1]:
                nm = ym_ts + pd.DateOffset(months=offset)
                nearby_months.add(f"{nm.year}-{nm.month:02d}")

            cusum_hit = bool(cusum_months & nearby_months)
            lstm_hit = bool(lstm_months & nearby_months)
            cusum_exact = ym in cusum_months
            lstm_exact = ym in lstm_months

            if cusum_hit and lstm_hit:
                state = "CRITICAL"
                alert_type = "Confirmed by both detectors"
                detector = "CUSUM+LSTM-AE"
            elif cusum_exact:
                state = "ALERT"
                alert_type = "Persistent degradation (CUSUM)"
                detector = "CUSUM"
            elif lstm_exact:
                state = "WATCH"
                alert_type = "Transient anomaly (LSTM-AE)"
                detector = "LSTM-AE"
            else:
                # PELT-only events
                state = "ALERT"
                alert_type = "Structural changepoint (PELT)"
                detector = "PELT"

            # Get top aspect delta for this event
            top_aspect = ""
            top_delta = 0.0
            direction = "unknown"
            if not all_deltas.empty:
                ev_deltas = all_deltas[
                    (all_deltas["parent_asin"] == asin)
                    & (pd.to_datetime(all_deltas["event_month"]).dt.strftime("%Y-%m") == ym)
                ]
                if not ev_deltas.empty:
                    best = ev_deltas.sort_values("abs_delta", ascending=False).iloc[0]
                    top_aspect = best["canonical_aspect"]
                    top_delta = round(float(best["delta"]) if pd.notna(best["delta"]) else 0.0, 3)
                    direction = best.get("direction", "unknown")

            # Review count in that month
            ym_ts_start = pd.Timestamp(ym + "-01")
            ym_ts_end = ym_ts_start + pd.DateOffset(months=1)
            prod_monthly = monthly_df[monthly_df["parent_asin"] == asin].copy()
            prod_monthly["year_month"] = pd.to_datetime(prod_monthly["year_month"])
            month_data = prod_monthly[prod_monthly["year_month"] == ym_ts_start]
            review_count = int(month_data["review_count"].sum()) if not month_data.empty else 0

            # Lead time: if CRITICAL, how many months LSTM-AE fired before CUSUM
            lead_time = None
            if state == "CRITICAL" and lstm_exact and cusum_exact:
                lead_time = 0  # Same month
            elif state == "CRITICAL":
                # Find earliest LSTM-AE in nearby, earliest CUSUM in nearby
                for offset in [-1, 0, 1]:
                    nm = ym_ts + pd.DateOffset(months=offset)
                    nm_ym = f"{nm.year}-{nm.month:02d}"
                    if nm_ym in lstm_months and ym in cusum_months:
                        lead_time = offset
                        break

            product_alerts.append({
                "parent_asin": asin,
                "product_name": name,
                "event_month": ym,
                "state": state,
                "type": alert_type,
                "detector": detector,
                "top_aspect": top_aspect,
                "top_delta": top_delta,
                "direction": direction,
                "review_count": review_count,
                "lead_time": lead_time,
            })

        alerts.extend(product_alerts)

        # Portfolio health
        n_critical = sum(1 for a in product_alerts if a["state"] == "CRITICAL")
        n_alert = sum(1 for a in product_alerts if a["state"] == "ALERT")
        n_watch = sum(1 for a in product_alerts if a["state"] == "WATCH")

        if n_critical > 0:
            health = "critical"
        elif n_alert > 0:
            health = "degraded"
        else:
            health = "healthy"

        top_issue = ""
        if product_alerts:
            worst = max(product_alerts, key=lambda a: abs(a["top_delta"]))
            top_issue = f"{worst['top_aspect']} ({worst['top_delta']:+.2f})"

        portfolio.append({
            "parent_asin": asin,
            "product_name": name,
            "health": health,
            "active_alerts": len(product_alerts),
            "critical": n_critical,
            "alerts": n_alert,
            "watches": n_watch,
            "top_issue": top_issue,
        })

    return {"alerts": alerts, "portfolio": portfolio}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("Generating dashboard data for new case study products")
    print("=" * 60)

    # Load data
    print("\n[1/6] Loading data...")
    monthly_df = pd.read_parquet(ROOT / "data" / "timeseries" / "aspect_sentiment_monthly.parquet")
    reviews_df = pd.read_parquet(
        ROOT / "data" / "processed" / "smartphone_reviews_clean.parquet",
        columns=["parent_asin", "timestamp", "rating", "review_text_combined",
                 "verified_purchase"],
    )
    absa_df = pd.read_parquet(ROOT / "data" / "processed" / "review_aspect_sentiment.parquet")
    scaffold_df = pd.read_parquet(ROOT / "data" / "processed" / "review_scaffold.parquet")
    print(f"  Monthly: {len(monthly_df)} rows, {monthly_df['parent_asin'].nunique()} products")
    print(f"  Reviews: {len(reviews_df)} rows")

    # Load LSTM-AE model
    print("\n[2/6] Loading LSTM-AE model...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = LSTMAutoencoder(input_dim=18, output_dim=9, hidden_dim=32, latent_dim=8)
    model_path = ROOT / "models" / "drift" / "lstm_ae" / "best_lstm_ae.pt"
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    print(f"  Model loaded on {device}")

    # Run detectors on each product
    print("\n[3/6] Running drift detectors...")
    all_events = []
    for asin, name in NEW_PRODUCTS.items():
        print(f"  {name}...", end=" ", flush=True)
        events = run_detectors(asin, monthly_df, model, device)
        n_cusum = len(events[events["detector"] == "CUSUM"]) if not events.empty else 0
        n_pelt = len(events[events["detector"] == "PELT"]) if not events.empty else 0
        n_lstm = len(events[events["detector"] == "LSTM-AE"]) if not events.empty else 0
        print(f"CUSUM={n_cusum}, PELT={n_pelt}, LSTM-AE={n_lstm}")
        all_events.append(events)

    events_df = pd.concat(all_events, ignore_index=True)
    print(f"  Total events: {len(events_df)}")

    # Analyze each product
    print("\n[4/6] Analyzing products (deltas, recon, quotes)...")
    all_results = []
    all_deltas_combined = []

    for asin, name in NEW_PRODUCTS.items():
        result, deltas, recon, quotes = analyze_product(
            asin, name, events_df, monthly_df,
            reviews_df, absa_df, scaffold_df,
            model, device,
        )
        if result:
            all_results.append(result)
        if not deltas.empty:
            all_deltas_combined.append(deltas)

    all_deltas_all = pd.concat(all_deltas_combined, ignore_index=True) if all_deltas_combined else pd.DataFrame()

    # Build alerts
    print("\n[5/6] Classifying alerts...")
    alerts_data = classify_alerts(events_df, all_deltas_all, monthly_df, NEW_PRODUCTS)
    n_crit = sum(1 for a in alerts_data["alerts"] if a["state"] == "CRITICAL")
    n_alert = sum(1 for a in alerts_data["alerts"] if a["state"] == "ALERT")
    n_watch = sum(1 for a in alerts_data["alerts"] if a["state"] == "WATCH")
    print(f"  {len(alerts_data['alerts'])} alerts: {n_crit} CRITICAL, {n_alert} ALERT, {n_watch} WATCH")

    # Export
    print("\n[6/6] Exporting...")
    DASHBOARD_OUT.mkdir(parents=True, exist_ok=True)
    RESULTS_OUT.mkdir(parents=True, exist_ok=True)

    # Summary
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

    # explainability.json — sanitize any stray NaN/Infinity that _NpEncoder
    # doesn't catch (e.g. plain Python float('nan') from pandas)
    dashboard_bundle = {"products": all_results, "summary": summary}
    explain_text = json.dumps(dashboard_bundle, indent=2, cls=_NpEncoder)
    import re
    explain_text = re.sub(r': NaN\b', ': null', explain_text)
    explain_text = re.sub(r': -?Infinity\b', ': null', explain_text)
    explain_path = DASHBOARD_OUT / "explainability.json"
    explain_path.write_text(explain_text, encoding="utf-8")
    print(f"  -> {explain_path}")

    # alerts.json
    alerts_path = DASHBOARD_OUT / "alerts.json"
    alerts_path.write_text(
        json.dumps(alerts_data, indent=2, cls=_NpEncoder), encoding="utf-8"
    )
    print(f"  -> {alerts_path}")

    # Per-product JSON in results/
    for result in all_results:
        p = RESULTS_OUT / f"product_{result['parent_asin']}.json"
        p.write_text(json.dumps(result, indent=2, cls=_NpEncoder), encoding="utf-8")

    # Summary to results/
    (RESULTS_OUT / "summary.json").write_text(
        json.dumps(summary, indent=2, cls=_NpEncoder), encoding="utf-8"
    )

    # Events + deltas parquet
    if not events_df.empty:
        events_df.to_parquet(RESULTS_OUT / "detection_events.parquet", index=False)
    if not all_deltas_all.empty:
        all_deltas_all.to_parquet(RESULTS_OUT / "aspect_deltas.parquet", index=False)

    print("\n" + "=" * 60)
    print("Done! Products in dashboard:")
    for r in all_results:
        print(f"  {r['product_name']}: {r['n_events']} events")
    print("=" * 60)


if __name__ == "__main__":
    main()
