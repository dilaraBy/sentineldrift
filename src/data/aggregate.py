"""Phase 2 -- Temporal aggregation of aspect-sentiment predictions to monthly time series.

Design decisions (multi-model consensus: Claude, GPT 5.4, Gemini 3.1 Pro, 8 April 2026):
    - Calendar months (not 30-day windows)
    - Shrinkage (k=5) for sparse months: n=0 -> masked, n=1-2 -> shrunk, n>=3 -> raw mean
    - Median / MAD normalization per product per aspect (outlier-robust)
    - MAD floor = 0.1 (if MAD < 0.1, fall back to MAD=1.0 to prevent LSTM gradient explosion)
    - Warm-up = first month WITH actual reviews per product (excluded from normalization fitting)
    - Star ratings aggregated separately as naive baseline
"""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "build_monthly_aspect_grid",
    "flag_warmup",
    "apply_shrinkage",
    "normalize_mad",
    "build_star_rating_baseline",
]

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _to_month_start(ts: pd.Series) -> pd.Series:
    """Convert timestamps to month-start (first day of month).

    Goes via Period to handle edge cases like end-of-month dates
    consistently (e.g. Jan 31 -> Jan 1, Feb 28 -> Feb 1).
    """
    return pd.to_datetime(ts).dt.to_period("M").dt.to_timestamp()


def _build_product_month_grid(scaffold: pd.DataFrame) -> pd.DataFrame:
    """Build a full calendar-month grid for each product's lifespan.

    Uses pd.period_range to avoid integer month arithmetic (Gemini review fix).
    """
    bounds = scaffold.groupby("parent_asin", as_index=False).agg(
        first_month=("year_month", "min"),
        last_month=("year_month", "max"),
    )
    rows = []
    for _, row in bounds.iterrows():
        months = pd.period_range(
            start=row["first_month"], end=row["last_month"], freq="M"
        ).to_timestamp()
        for m in months:
            rows.append({"parent_asin": row["parent_asin"], "year_month": m})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_monthly_aspect_grid(
    aspect_df: pd.DataFrame,
    scaffold_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build the full product x month x aspect grid with raw monthly means.

    Parameters
    ----------
    aspect_df : DataFrame with columns [review_pk, parent_asin, timestamp,
        canonical_aspect, sentiment_score] (already filtered to pyabsa_apc).
    scaffold_df : DataFrame with columns [review_pk, parent_asin, timestamp,
        rating, verified_purchase].

    Returns
    -------
    Long-format DataFrame with one row per (parent_asin, year_month,
    canonical_aspect). Columns include: raw_mean_sentiment, mention_count,
    review_count, log_review_count, verified_ratio, aspect_mask.
    """
    # Prepare timestamps
    aspect = aspect_df.copy()
    aspect["year_month"] = _to_month_start(aspect["timestamp"])

    scaffold = scaffold_df.copy()
    scaffold["year_month"] = _to_month_start(scaffold["timestamp"])

    # Canonical aspects from the data
    aspects = sorted(aspect["canonical_aspect"].dropna().unique())

    # Build full product-month grid from scaffold
    product_month_grid = _build_product_month_grid(scaffold)

    # Cross-join with aspects: ensures every product-month has all 9 aspect
    # rows, even if no reviews mentioned that aspect in that month
    aspect_levels = pd.DataFrame({"canonical_aspect": aspects})
    full_grid = product_month_grid.merge(aspect_levels, how="cross")

    # Aggregate aspect predictions: raw mean + mention count per cell
    aspect_monthly = (
        aspect
        .groupby(["parent_asin", "year_month", "canonical_aspect"], as_index=False)
        .agg(
            raw_mean_sentiment=("sentiment_score", "mean"),
            mention_count=("sentiment_score", "size"),
        )
    )
    aspect_monthly["mention_count"] = aspect_monthly["mention_count"].astype(int)

    # Aggregate scaffold: review count + verified ratio per product-month
    scaffold_monthly = (
        scaffold
        .groupby(["parent_asin", "year_month"], as_index=False)
        .agg(
            review_count=("review_pk", "nunique"),
            verified_ratio=("verified_purchase", "mean"),
        )
    )

    # Join everything
    grid = (
        full_grid
        .merge(aspect_monthly,
               on=["parent_asin", "year_month", "canonical_aspect"], how="left")
        .merge(scaffold_monthly,
               on=["parent_asin", "year_month"], how="left")
        .sort_values(["parent_asin", "year_month", "canonical_aspect"])
        .reset_index(drop=True)
    )

    # Fill missing counts
    grid["mention_count"] = grid["mention_count"].fillna(0).astype(int)
    grid["review_count"] = grid["review_count"].fillna(0).astype(int)
    # log1p(x) = log(1 + x): handles zero counts gracefully (log1p(0) = 0)
    grid["log_review_count"] = np.log1p(grid["review_count"].astype(float))
    grid["verified_ratio"] = grid["verified_ratio"].fillna(0.0)
    grid["aspect_mask"] = grid["mention_count"] > 0

    return grid


def flag_warmup(grid_df: pd.DataFrame) -> pd.DataFrame:
    """Mark the first month WITH actual reviews per product as warm-up.

    Gemini review fix: use first month with review_count > 0, not just
    the first month in the calendar grid (which may be empty).

    Returns a copy with boolean ``is_warmup`` column.
    """
    grid = grid_df.copy()

    # Find first month with actual reviews per product
    months_with_reviews = grid[grid["review_count"] > 0][
        ["parent_asin", "year_month"]
    ].drop_duplicates()
    first_review_month = (
        months_with_reviews
        .groupby("parent_asin", as_index=False)["year_month"]
        .min()
        .rename(columns={"year_month": "_first_review_month"})
    )

    grid = grid.merge(first_review_month, on="parent_asin", how="left")
    grid["is_warmup"] = grid["year_month"] == grid["_first_review_month"]
    grid.drop(columns=["_first_review_month"], inplace=True)

    return grid


def apply_shrinkage(grid_df: pd.DataFrame, k: float = 5.0) -> pd.DataFrame:
    """Apply sparse-month shrinkage toward the product-aspect lifetime mean.

    Rules:
        - mention_count == 0  ->  shrunk_score = NaN (masked)
        - mention_count 1-2   ->  shrink toward lifetime mean using k
        - mention_count >= 3  ->  keep raw monthly mean

    The lifetime prior is a mention-count-weighted mean per (product, aspect)
    computed from post-warm-up observed months. Falls back to all observed
    months if no post-warm-up data exists.

    Design note: weighted prior anchors to high-volume periods. For drift
    detection, unweighted monthly means may preserve drift signals better.
    This is documented as a sensitivity check for Phase 3.
    """
    grid = grid_df.copy()
    if "is_warmup" not in grid.columns:
        grid = flag_warmup(grid)

    # Compute lifetime mean per product-aspect (post-warm-up, weighted by mentions)
    observed = grid[(grid["mention_count"] > 0) & (~grid["is_warmup"])].copy()

    if len(observed) == 0:
        # Fallback: use all observed months
        observed = grid[grid["mention_count"] > 0].copy()

    # Weighted lifetime mean: sum(n_i * x_i) / sum(n_i) per product-aspect.
    # This anchors the shrinkage prior to high-volume months where the
    # mean sentiment is more reliably estimated.
    observed["_wx"] = observed["mention_count"] * observed["raw_mean_sentiment"]
    lifetime = (
        observed
        .groupby(["parent_asin", "canonical_aspect"], as_index=False)
        .agg(_sum_wx=("_wx", "sum"), _sum_n=("mention_count", "sum"))
    )
    lifetime["lifetime_mean"] = lifetime["_sum_wx"] / lifetime["_sum_n"]
    lifetime.drop(columns=["_sum_wx", "_sum_n"], inplace=True)

    grid = grid.merge(
        lifetime, on=["parent_asin", "canonical_aspect"], how="left"
    )

    # Bayesian shrinkage: (n * raw + k * prior) / (n + k).
    # When n is small (1-2 mentions), the result is pulled toward the
    # lifetime mean. When n >= 3, we trust the monthly raw mean.
    n = grid["mention_count"].astype(float)
    raw = grid["raw_mean_sentiment"]
    prior = grid["lifetime_mean"]

    shrunk_values = (n * raw + k * prior) / (n + k)

    grid["shrunk_score"] = np.where(
        grid["mention_count"] == 0,
        np.nan,                          # n=0: masked
        np.where(
            grid["mention_count"] >= 3,
            raw,                          # n>=3: raw mean
            shrunk_values,                # n=1-2: shrunk
        ),
    )

    return grid


def normalize_mad(
    grid_df: pd.DataFrame,
    mad_floor: float = 0.1,
) -> pd.DataFrame:
    """Median/MAD-normalize monthly aspect scores per product-aspect.

    Median and MAD are computed on post-warm-up observed months only.

    Gemini critical fix: if MAD < mad_floor, fall back to MAD=1.0 (centering
    only, no scaling). This prevents LSTM gradient explosion from values
    like (x - median) / 1e-6 = 100,000.

    Parameters
    ----------
    grid_df : DataFrame with shrunk_score, mention_count, is_warmup columns.
    mad_floor : Minimum MAD threshold. Below this, MAD is set to 1.0.
    """
    grid = grid_df.copy()
    if "is_warmup" not in grid.columns:
        grid = flag_warmup(grid)

    # Fit on post-warm-up observed months only
    fit_mask = (
        (~grid["is_warmup"])
        & (grid["mention_count"] > 0)
        & grid["shrunk_score"].notna()
    )

    # Compute median per product-aspect
    medians = (
        grid.loc[fit_mask]
        .groupby(["parent_asin", "canonical_aspect"], as_index=False)
        .agg(aspect_median=("shrunk_score", "median"))
    )

    grid = grid.merge(
        medians, on=["parent_asin", "canonical_aspect"], how="left"
    )

    # Compute MAD per product-aspect
    grid["_abs_dev"] = (grid["shrunk_score"] - grid["aspect_median"]).abs()
    mad_df = (
        grid.loc[fit_mask]
        .groupby(["parent_asin", "canonical_aspect"], as_index=False)
        .agg(aspect_mad=("_abs_dev", "median"))
    )
    # Scale by 1.4826 to make MAD consistent with standard deviation
    # under a normal distribution (MAD * 1.4826 ≈ sigma)
    mad_df["aspect_mad"] = mad_df["aspect_mad"] * 1.4826

    grid = grid.merge(
        mad_df, on=["parent_asin", "canonical_aspect"], how="left"
    )

    # Gemini fix: fall back to MAD=1.0 if MAD is too small
    grid["aspect_mad"] = np.where(
        grid["aspect_mad"] < mad_floor, 1.0, grid["aspect_mad"]
    )

    # Normalize
    grid["norm_score"] = np.where(
        grid["shrunk_score"].isna(),
        np.nan,
        (grid["shrunk_score"] - grid["aspect_median"]) / grid["aspect_mad"],
    )

    # Clip to [-5, 5] to prevent extreme normalized values from destabilising
    # LSTM training (Gemini recommendation)
    grid["norm_score"] = grid["norm_score"].clip(-5.0, 5.0)

    # Fix aspect_mask: must be True ONLY when norm_score is valid (GPT review fix).
    # A cell with mentions only during warm-up may have aspect_mask=True but
    # NaN norm_score after normalization. The LSTM loss uses this mask.
    grid["aspect_mask"] = grid["aspect_mask"] & grid["norm_score"].notna()

    grid.drop(columns=["_abs_dev"], inplace=True)
    return grid


def normalize_mad_reference(
    grid_df: pd.DataFrame,
    n_baseline: int = 12,
    min_baseline: int = 6,
    mad_floor: float = 0.1,
) -> pd.DataFrame:
    """Reference-window MAD normalization for drift detection.

    Fits median/MAD on the FIRST n_baseline observed post-warm-up months
    per product-aspect. This avoids the full-timeline normalization problem
    where drift periods inflate MAD and compress the drift signal.

    Multi-model consensus (Round 3): full-timeline MAD compresses drift
    by up to 5x. Reference-window preserves the signal.

    Parameters
    ----------
    grid_df : DataFrame with shrunk_score, mention_count, is_warmup columns.
        Must already have normalize_mad() applied (for norm_score column).
    n_baseline : Number of first observed months to use as baseline.
    min_baseline : Minimum observed months required. Products with fewer
        get baseline_sufficient=False.
    mad_floor : Minimum MAD (below this, MAD=1.0).
    """
    grid = grid_df.copy()
    if "is_warmup" not in grid.columns:
        grid = flag_warmup(grid)

    # For each product-aspect, find the first n_baseline observed post-warm-up months
    observed = grid[
        (~grid["is_warmup"])
        & (grid["mention_count"] > 0)
        & grid["shrunk_score"].notna()
    ].copy()

    # Rank observed months by time within each product-aspect
    observed["_obs_rank"] = observed.groupby(
        ["parent_asin", "canonical_aspect"]
    )["year_month"].rank(method="dense").astype(int)

    # Keep only the first n_baseline observed months
    baseline = observed[observed["_obs_rank"] <= n_baseline].copy()

    # Compute baseline median per product-aspect
    ref_medians = (
        baseline
        .groupby(["parent_asin", "canonical_aspect"], as_index=False)
        .agg(
            ref_median=("shrunk_score", "median"),
            ref_n_baseline=("shrunk_score", "size"),
        )
    )

    grid = grid.merge(
        ref_medians, on=["parent_asin", "canonical_aspect"], how="left"
    )

    # Compute baseline MAD
    baseline_with_med = baseline.merge(
        ref_medians[["parent_asin", "canonical_aspect", "ref_median"]],
        on=["parent_asin", "canonical_aspect"], how="left",
    )
    baseline_with_med["_ref_abs_dev"] = (
        baseline_with_med["shrunk_score"] - baseline_with_med["ref_median"]
    ).abs()

    ref_mads = (
        baseline_with_med
        .groupby(["parent_asin", "canonical_aspect"], as_index=False)
        .agg(ref_mad=("_ref_abs_dev", "median"))
    )
    ref_mads["ref_mad"] = ref_mads["ref_mad"] * 1.4826  # normal consistency

    grid = grid.merge(
        ref_mads, on=["parent_asin", "canonical_aspect"], how="left"
    )

    # MAD floor
    grid["ref_mad"] = np.where(
        grid["ref_mad"] < mad_floor, 1.0, grid["ref_mad"]
    )

    # Baseline sufficiency flag
    grid["baseline_sufficient"] = grid["ref_n_baseline"] >= min_baseline

    # Normalize using reference window
    grid["norm_score_ref"] = np.where(
        grid["shrunk_score"].isna() | ~grid["baseline_sufficient"],
        np.nan,
        (grid["shrunk_score"] - grid["ref_median"]) / grid["ref_mad"],
    )

    # Clip for LSTM safety
    grid["norm_score_ref"] = grid["norm_score_ref"].clip(-5.0, 5.0)

    return grid


def build_star_rating_baseline(scaffold_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate scaffold star ratings to monthly product timeline.

    Returns one row per (parent_asin, year_month) with: review_count,
    log_review_count, mean_rating, pct_low_rating (1-2 stars).

    Missing months in a product's lifespan get review_count=0 and NaN
    for rating aggregates.
    """
    scaffold = scaffold_df.copy()
    scaffold["year_month"] = _to_month_start(scaffold["timestamp"])
    scaffold["is_low_rating"] = scaffold["rating"].le(2).astype(float)

    product_month_grid = _build_product_month_grid(scaffold)

    star_monthly = (
        scaffold
        .groupby(["parent_asin", "year_month"], as_index=False)
        .agg(
            review_count=("review_pk", "nunique"),
            mean_rating=("rating", "mean"),
            pct_low_rating=("is_low_rating", "mean"),
            verified_ratio=("verified_purchase", "mean"),
        )
    )

    baseline = (
        product_month_grid
        .merge(star_monthly, on=["parent_asin", "year_month"], how="left")
        .sort_values(["parent_asin", "year_month"])
        .reset_index(drop=True)
    )

    baseline["review_count"] = baseline["review_count"].fillna(0).astype(int)
    baseline["log_review_count"] = np.log1p(baseline["review_count"].astype(float))

    return baseline
