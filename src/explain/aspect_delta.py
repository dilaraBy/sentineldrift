"""Before/after aspect sentiment ranking around detected drift events.

Design decisions (aligned with Phase 4 plan):
    - Compute deltas on raw_mean_sentiment (not norm_score) for interpretability
    - Minimum observation rule: min_obs=2 months per window side
    - Coverage score shown alongside every delta
    - Bootstrap CIs only for flagship analyses (Nexus 6P)
    - Random-window null distribution for statistical context
"""
from __future__ import annotations

import numpy as np
import pandas as pd


__all__ = [
    "compute_event_delta",
    "rank_aspects",
    "compute_all_events",
    "bootstrap_delta_ci",
    "random_window_null",
]


# ---------------------------------------------------------------------------
# Core delta computation
# ---------------------------------------------------------------------------

def compute_event_delta(
    monthly_df: pd.DataFrame,
    product: str,
    event_month: str | pd.Timestamp,
    aspects: list[str],
    window: int = 3,
    min_obs: int = 2,
    score_col: str = "raw_mean_sentiment",
    count_col: str = "mention_count",
) -> pd.DataFrame:
    """Compute before/after aspect sentiment delta around a detected event.

    For each aspect:
    - pre_mean: mean sentiment in [event_month - window, event_month)
    - post_mean: mean sentiment in [event_month, event_month + window)
    - delta: post_mean - pre_mean
    - coverage: (obs_pre + obs_post) / (2 * window)
    - confidence: "high" if obs_pre >= min_obs AND obs_post >= min_obs

    Edge cases:
    - Event near timeline start/end: clip window, flag as partial_window
    - Missing aspects in a window: NaN delta, low confidence

    Parameters
    ----------
    monthly_df : DataFrame with [parent_asin, year_month, canonical_aspect,
        raw_mean_sentiment, mention_count, aspect_mask].
    product : parent_asin to analyze.
    event_month : Month of the detected event.
    aspects : List of canonical aspect names.
    window : Number of months for pre/post comparison windows.
    min_obs : Minimum observed months per side for high confidence.
    score_col : Column to use for sentiment scores.
    count_col : Column to use for mention counts.

    Returns
    -------
    DataFrame with columns [canonical_aspect, pre_mean, post_mean, delta,
        abs_delta, coverage, confidence, mention_count_pre, mention_count_post,
        obs_pre, obs_post, partial_window].
    """
    event_month = pd.Timestamp(event_month)

    # Filter to product
    pdf = monthly_df[monthly_df["parent_asin"] == product].copy()
    if pdf.empty:
        return _empty_delta_df(aspects)

    pdf["year_month"] = pd.to_datetime(pdf["year_month"])

    # Determine timeline bounds
    timeline_min = pdf["year_month"].min()
    timeline_max = pdf["year_month"].max()

    # Define half-open comparison windows:
    # Pre:  [event - window, event)   — what sentiment looked like BEFORE
    # Post: [event, event + window)   — what sentiment looks like AFTER
    pre_start = event_month - pd.DateOffset(months=window)
    pre_end = event_month  # exclusive
    post_start = event_month  # inclusive
    post_end = event_month + pd.DateOffset(months=window)

    # Partial window check: right side adds +1 month because post window uses
    # half-open [event, event+window) and timeline_max is the last observed
    # month-start — post_end naturally overshoots by 1 when event IS last month.
    partial = (pre_start < timeline_min) or (post_end > timeline_max + pd.DateOffset(months=1))

    results = []
    for asp in aspects:
        asp_data = pdf[pdf["canonical_aspect"] == asp]

        # Pre-window: [event - window, event)
        pre = asp_data[
            (asp_data["year_month"] >= pre_start)
            & (asp_data["year_month"] < pre_end)
            & asp_data["aspect_mask"]
        ]

        # Post-window: [event, event + window)
        post = asp_data[
            (asp_data["year_month"] >= post_start)
            & (asp_data["year_month"] < post_end)
            & asp_data["aspect_mask"]
        ]

        obs_pre = len(pre)
        obs_post = len(post)

        pre_mean = pre[score_col].mean() if obs_pre > 0 else np.nan
        post_mean = post[score_col].mean() if obs_post > 0 else np.nan

        # Delta: positive = improvement, negative = deterioration
        delta = post_mean - pre_mean if (obs_pre > 0 and obs_post > 0) else np.nan

        mention_pre = int(pre[count_col].sum()) if obs_pre > 0 else 0
        mention_post = int(post[count_col].sum()) if obs_post > 0 else 0

        # Coverage: proportion of possible month-slots that had observations
        # (1.0 = both pre and post fully observed, 0.5 = half-observed)
        coverage = (obs_pre + obs_post) / (2 * window) if window > 0 else 0.0

        # Confidence: "high" only if both sides have enough observations
        # to compute a meaningful mean
        confidence = (
            "high" if (obs_pre >= min_obs and obs_post >= min_obs) else "low"
        )

        results.append({
            "canonical_aspect": asp,
            "pre_mean": pre_mean,
            "post_mean": post_mean,
            "delta": delta,
            "abs_delta": abs(delta) if pd.notna(delta) else np.nan,
            "coverage": coverage,
            "confidence": confidence,
            "mention_count_pre": mention_pre,
            "mention_count_post": mention_post,
            "obs_pre": obs_pre,
            "obs_post": obs_post,
            "partial_window": partial,
        })

    return pd.DataFrame(results)


def _empty_delta_df(aspects: list[str]) -> pd.DataFrame:
    """Return an empty DataFrame with the correct schema."""
    return pd.DataFrame({
        "canonical_aspect": aspects,
        "pre_mean": np.nan,
        "post_mean": np.nan,
        "delta": np.nan,
        "abs_delta": np.nan,
        "coverage": 0.0,
        "confidence": "low",
        "mention_count_pre": 0,
        "mention_count_post": 0,
        "obs_pre": 0,
        "obs_post": 0,
        "partial_window": True,
    })


# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------

def rank_aspects(deltas_df: pd.DataFrame) -> pd.DataFrame:
    """Sort aspects by |delta| descending. Annotate direction.

    Tie-break by coverage, then mention_count (post).

    Returns
    -------
    Sorted DataFrame with added columns [rank, direction].
    """
    df = deltas_df.copy()

    # Direction annotation (delta == 0 is neutral, not improvement)
    df["direction"] = np.select(
        [df["delta"].isna(), df["delta"] < 0, df["delta"] > 0],
        ["unknown", "deterioration", "improvement"],
        default="neutral",
    )

    # Sort: |delta| descending, then coverage descending, then mentions descending
    df = df.sort_values(
        ["abs_delta", "coverage", "mention_count_post"],
        ascending=[False, False, False],
        na_position="last",
    ).reset_index(drop=True)

    df["rank"] = range(1, len(df) + 1)

    return df


# ---------------------------------------------------------------------------
# Batch computation
# ---------------------------------------------------------------------------

def compute_all_events(
    monthly_df: pd.DataFrame,
    events_df: pd.DataFrame,
    aspects: list[str],
    **kwargs,
) -> pd.DataFrame:
    """Batch compute deltas for all events across all products.

    Parameters
    ----------
    monthly_df : Full timeseries DataFrame.
    events_df : DataFrame with [parent_asin, event_month, detector] columns.
    aspects : List of canonical aspect names.
    **kwargs : Passed to compute_event_delta (window, min_obs, etc.).

    Returns
    -------
    DataFrame with [parent_asin, event_month, detector, canonical_aspect,
        ...all delta columns].
    """
    all_deltas = []

    for _, event in events_df.iterrows():
        delta_df = compute_event_delta(
            monthly_df=monthly_df,
            product=event["parent_asin"],
            event_month=event["event_month"],
            aspects=aspects,
            **kwargs,
        )
        delta_df = rank_aspects(delta_df)
        delta_df["parent_asin"] = event["parent_asin"]
        delta_df["event_month"] = event["event_month"]
        delta_df["detector"] = event.get("detector", "unknown")
        all_deltas.append(delta_df)

    if not all_deltas:
        return pd.DataFrame()

    return pd.concat(all_deltas, ignore_index=True)


# ---------------------------------------------------------------------------
# Bootstrap confidence intervals
# ---------------------------------------------------------------------------

def bootstrap_delta_ci(
    absa_df: pd.DataFrame,
    product: str,
    event_month: str | pd.Timestamp,
    aspect: str,
    window: int = 3,
    n_boot: int = 1000,
    ci: float = 0.95,
) -> dict:
    """Bootstrap CI for aspect delta by resampling ABSA mention-level predictions.

    Resamples sentiment scores within the pre and post windows independently,
    recomputes mean sentiment per window, then computes the delta.

    Parameters
    ----------
    absa_df : ABSA predictions with [review_pk, parent_asin, timestamp,
        canonical_aspect, sentiment_score].
    product : parent_asin to analyze.
    event_month : Detected event month.
    aspect : Canonical aspect to bootstrap.
    window : Window size in months.
    n_boot : Number of bootstrap iterations.
    ci : Confidence interval level (0-1).

    Returns
    -------
    Dict with {delta, ci_lower, ci_upper, n_reviews_pre, n_reviews_post}.
    """
    event_month = pd.Timestamp(event_month)

    pre_start = event_month - pd.DateOffset(months=window)
    post_end = event_month + pd.DateOffset(months=window)

    # Filter ABSA predictions to product + aspect
    mask = (
        (absa_df["parent_asin"] == product)
        & (absa_df["canonical_aspect"] == aspect)
    )
    asp_reviews = absa_df[mask].copy()
    asp_reviews["timestamp"] = pd.to_datetime(asp_reviews["timestamp"])

    # Split into pre and post
    pre = asp_reviews[
        (asp_reviews["timestamp"] >= pre_start)
        & (asp_reviews["timestamp"] < event_month)
    ]["sentiment_score"].values

    post = asp_reviews[
        (asp_reviews["timestamp"] >= event_month)
        & (asp_reviews["timestamp"] < post_end)
    ]["sentiment_score"].values

    if len(pre) == 0 or len(post) == 0:
        return {
            "delta": np.nan,
            "ci_lower": np.nan,
            "ci_upper": np.nan,
            "n_reviews_pre": len(pre),
            "n_reviews_post": len(post),
        }

    # Fixed seed for reproducibility across runs
    rng = np.random.default_rng(42)
    boot_deltas = np.empty(n_boot)

    for b in range(n_boot):
        pre_sample = rng.choice(pre, size=len(pre), replace=True)
        post_sample = rng.choice(post, size=len(post), replace=True)
        boot_deltas[b] = post_sample.mean() - pre_sample.mean()

    alpha = 1 - ci
    lower = np.percentile(boot_deltas, 100 * alpha / 2)
    upper = np.percentile(boot_deltas, 100 * (1 - alpha / 2))

    return {
        "delta": post.mean() - pre.mean(),
        "ci_lower": lower,
        "ci_upper": upper,
        "n_reviews_pre": len(pre),
        "n_reviews_post": len(post),
    }


# ---------------------------------------------------------------------------
# Null distribution (random windows)
# ---------------------------------------------------------------------------

def random_window_null(
    monthly_df: pd.DataFrame,
    product: str,
    aspects: list[str],
    window: int = 3,
    n_samples: int = 500,
    score_col: str = "raw_mean_sentiment",
) -> pd.DataFrame:
    """Generate null distribution of deltas from random window placements.

    Places random split points within a product's timeline, computes
    pre/post deltas for each aspect at each split. Used to test whether
    observed event deltas are unusual.

    Parameters
    ----------
    monthly_df : Full timeseries DataFrame.
    product : parent_asin.
    aspects : Canonical aspect list.
    window : Window size in months.
    n_samples : Number of random placements.
    score_col : Sentiment score column.

    Returns
    -------
    DataFrame with [sample_idx, canonical_aspect, delta].
    """
    pdf = monthly_df[monthly_df["parent_asin"] == product].copy()
    pdf["year_month"] = pd.to_datetime(pdf["year_month"])

    months = sorted(pdf["year_month"].unique())
    if len(months) < 2 * window + 1:
        return pd.DataFrame(columns=["sample_idx", "canonical_aspect", "delta"])

    # Valid split range: at least `window` months chronological buffer on each side
    timeline_min = months[0]
    timeline_max = months[-1]
    valid_start = timeline_min + pd.DateOffset(months=window)
    valid_end = timeline_max - pd.DateOffset(months=window)
    valid_months = [m for m in months if valid_start <= m <= valid_end]
    if len(valid_months) == 0:
        return pd.DataFrame(columns=["sample_idx", "canonical_aspect", "delta"])

    rng = np.random.default_rng(42)
    chosen = rng.choice(len(valid_months), size=n_samples, replace=True)

    # Pre-filter aspect data once outside the sampling loop to avoid
    # n_samples * n_aspects redundant DataFrame filters
    aspect_data_map = {}
    for asp in aspects:
        mask = (pdf["canonical_aspect"] == asp) & pdf["aspect_mask"].fillna(False)
        aspect_data_map[asp] = pdf[mask]

    results = []
    for i, idx in enumerate(chosen):
        split_month = valid_months[idx]
        for asp in aspects:
            asp_data = aspect_data_map[asp]

            pre = asp_data[
                (asp_data["year_month"] >= split_month - pd.DateOffset(months=window))
                & (asp_data["year_month"] < split_month)
            ][score_col]

            post = asp_data[
                (asp_data["year_month"] >= split_month)
                & (asp_data["year_month"] < split_month + pd.DateOffset(months=window))
            ][score_col]

            if len(pre) > 0 and len(post) > 0:
                delta = post.mean() - pre.mean()
            else:
                delta = np.nan

            results.append({
                "sample_idx": i,
                "canonical_aspect": asp,
                "delta": delta,
            })

    return pd.DataFrame(results)
