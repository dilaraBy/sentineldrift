"""Review text evidence selection for drift event explanation.

Selects representative and extreme review quotes from drift windows,
filtered by ABSA aspect detection. Provides keyword-based evidence
for known product issues (e.g., Nexus 6P bootloop).

Design decisions:
    - Both "representative" (median sentiment) and "extreme" (most negative) quotes
    - Aspect-filtered: only quotes where ABSA detected the target aspect
    - TF-IDF deduplication at cosine > 0.9
    - Keyword search for Nexus 6P narrative
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


__all__ = [
    "select_quotes",
    "keyword_evidence",
    "NEXUS_6P_KEYWORDS",
]


# Curated keywords for Nexus 6P (known real-world bootloop issue)
NEXUS_6P_KEYWORDS = [
    "bootloop", "bricked", "stuck", "restart", "won't turn on",
    "RMA", "warranty", "replacement", "overheat", "battery drain",
    "shutdown", "freeze", "unresponsive",
]


# ---------------------------------------------------------------------------
# Quote selection
# ---------------------------------------------------------------------------

def select_quotes(
    reviews_df: pd.DataFrame,
    absa_df: pd.DataFrame,
    scaffold_df: pd.DataFrame,
    product: str,
    event_month: str | pd.Timestamp,
    top_aspects: list[str],
    window: int = 3,
    n_quotes: int = 6,
    max_chars: int = 400,
    dedup_threshold: float = 0.9,
) -> pd.DataFrame:
    """Select representative review quotes from drift windows.

    Strategy (per aspect):
    1. Filter reviews to post-window [event_month, event_month + window)
    2. Keep only reviews where ABSA detected the aspect
    3. Select:
       - 1 "representative" quote (sentiment closest to window median)
       - 1 "extreme" quote (most negative sentiment, excluding rep)
    4. Truncate to max_chars on word boundary, preserve original casing
    5. Deduplicate near-identical reviews (cosine > threshold on TF-IDF)

    Parameters
    ----------
    reviews_df : Clean reviews with [parent_asin, timestamp, review_text_combined,
        rating, user_id].
    absa_df : ABSA predictions with [review_pk, parent_asin, timestamp,
        canonical_aspect, sentiment_score].
    scaffold_df : Review scaffold with [review_pk, parent_asin, timestamp].
    product : parent_asin.
    event_month : Detected event month.
    top_aspects : List of aspects to find quotes for (ordered by importance).
    window : Window size in months (post-event).
    n_quotes : Target total number of quotes.
    max_chars : Maximum character length per quote.
    dedup_threshold : Cosine similarity threshold for deduplication.

    Returns
    -------
    DataFrame with [parent_asin, event_month, canonical_aspect,
        review_text_snippet, sentiment_score, quote_type, review_month, stars].
    """
    event_month = pd.Timestamp(event_month)
    post_start = event_month
    post_end = event_month + pd.DateOffset(months=window)

    # Use scaffold_df as bridge: it has review_pk + parent_asin + timestamp.
    scaffold_sub = scaffold_df[scaffold_df["parent_asin"] == product].copy()
    scaffold_sub["timestamp"] = pd.to_datetime(scaffold_sub["timestamp"])

    reviews_sub = reviews_df[reviews_df["parent_asin"] == product].copy()
    reviews_sub["timestamp"] = pd.to_datetime(reviews_sub["timestamp"])

    # Join scaffold -> reviews via review_pk if available (unique key),
    # otherwise fall back to timestamp with dedup to prevent row multiplication.
    if "review_pk" in reviews_sub.columns:
        joined = scaffold_sub.merge(
            reviews_sub[["review_pk", "review_text_combined", "rating"]],
            on="review_pk",
            how="inner",
        )
    else:
        reviews_deduped = reviews_sub.drop_duplicates(
            subset=["parent_asin", "timestamp", "review_text_combined"],
        )
        joined = scaffold_sub.merge(
            reviews_deduped[["parent_asin", "timestamp", "review_text_combined", "rating"]],
            on=["parent_asin", "timestamp"],
            how="inner",
        )

    # Join to ABSA predictions via review_pk (unique key)
    absa_sub = absa_df[absa_df["parent_asin"] == product].copy()
    absa_sub["timestamp"] = pd.to_datetime(absa_sub["timestamp"])

    review_aspects = joined.merge(
        absa_sub[["review_pk", "canonical_aspect", "sentiment_score"]],
        on="review_pk",
        how="inner",
    )

    # Filter to post-event window
    review_aspects = review_aspects[
        (review_aspects["timestamp"] >= post_start)
        & (review_aspects["timestamp"] < post_end)
    ]

    if review_aspects.empty:
        return pd.DataFrame(columns=[
            "parent_asin", "event_month", "canonical_aspect",
            "review_text_snippet", "sentiment_score", "quote_type",
            "review_month", "stars",
        ])

    review_aspects["review_month"] = (
        pd.to_datetime(review_aspects["timestamp"]).dt.to_period("M").astype(str)
    )

    all_quotes = []
    quotes_per_aspect = max(2, n_quotes // max(len(top_aspects), 1))

    for asp in top_aspects:
        asp_reviews = review_aspects[review_aspects["canonical_aspect"] == asp].copy()
        if asp_reviews.empty:
            continue

        # Drop duplicates on review text
        asp_reviews = asp_reviews.drop_duplicates(subset=["review_text_combined"])

        median_sent = asp_reviews["sentiment_score"].median()

        # Representative: closest to median
        asp_reviews["_dist_to_median"] = (asp_reviews["sentiment_score"] - median_sent).abs()
        rep = asp_reviews.nsmallest(1, "_dist_to_median")

        # Extreme: most negative, excluding rep to avoid duplicate quotes
        extreme_candidates = asp_reviews[~asp_reviews.index.isin(rep.index)]
        extreme = (
            extreme_candidates.nsmallest(1, "sentiment_score")
            if not extreme_candidates.empty
            else pd.DataFrame()
        )

        added_for_asp = 0
        for quote_type, subset in [("representative", rep), ("extreme", extreme)]:
            if subset.empty:
                continue
            for _, row in subset.iterrows():
                text = str(row["review_text_combined"])
                if len(text) > max_chars:
                    text = text[:max_chars].rsplit(" ", 1)[0] + "..."

                stars = int(row["rating"]) if pd.notna(row["rating"]) else 0

                all_quotes.append({
                    "parent_asin": product,
                    "event_month": str(event_month.date()),
                    "canonical_aspect": asp,
                    "review_text_snippet": text,
                    "sentiment_score": row["sentiment_score"],
                    "quote_type": quote_type,
                    "review_month": row["review_month"],
                    "stars": stars,
                })
                added_for_asp += 1

            if added_for_asp >= quotes_per_aspect:
                break

        if len(all_quotes) >= n_quotes:
            break

    result = pd.DataFrame(all_quotes)

    # Deduplicate near-identical quotes using TF-IDF cosine
    if len(result) > 1:
        result = _dedup_quotes(result, threshold=dedup_threshold)

    return result.head(n_quotes).reset_index(drop=True)


def _dedup_quotes(quotes_df: pd.DataFrame, threshold: float = 0.9) -> pd.DataFrame:
    """Remove near-duplicate quotes using TF-IDF cosine similarity."""
    texts = quotes_df["review_text_snippet"].tolist()
    if len(texts) < 2:
        return quotes_df

    try:
        vectorizer = TfidfVectorizer(max_features=1000, stop_words="english")
        tfidf = vectorizer.fit_transform(texts)
        sim_matrix = cosine_similarity(tfidf)

        keep = [True] * len(texts)
        for i in range(len(texts)):
            if not keep[i]:
                continue
            for j in range(i + 1, len(texts)):
                if keep[j] and sim_matrix[i, j] > threshold:
                    keep[j] = False

        return quotes_df[keep].copy()
    except ValueError:
        # Empty vocabulary (all stop words / punctuation) — return as-is
        return quotes_df


# ---------------------------------------------------------------------------
# Keyword evidence
# ---------------------------------------------------------------------------

def keyword_evidence(
    reviews_df: pd.DataFrame,
    product: str,
    event_month: str | pd.Timestamp,
    keywords: list[str],
    window: int = 3,
) -> list[dict]:
    """Count keyword hits in pre vs post window.

    Parameters
    ----------
    reviews_df : Clean reviews DataFrame.
    product : parent_asin.
    event_month : Detected event month.
    keywords : List of keywords to search for.
    window : Window size in months.

    Returns
    -------
    List of dicts with {keyword, count_pre, count_post, ratio, sample_quote}.
    """
    event_month = pd.Timestamp(event_month)
    pre_start = event_month - pd.DateOffset(months=window)
    post_end = event_month + pd.DateOffset(months=window)

    prod_reviews = reviews_df[reviews_df["parent_asin"] == product].copy()
    prod_reviews["timestamp"] = pd.to_datetime(prod_reviews["timestamp"])

    pre = prod_reviews[
        (prod_reviews["timestamp"] >= pre_start)
        & (prod_reviews["timestamp"] < event_month)
    ]
    post = prod_reviews[
        (prod_reviews["timestamp"] >= event_month)
        & (prod_reviews["timestamp"] < post_end)
    ]

    results = []
    for kw in keywords:
        kw_lower = kw.lower()

        # Use regex=False to avoid crashes on keywords with special chars
        pre_hits = pre[
            pre["review_text_combined"].str.contains(kw_lower, case=False, regex=False, na=False)
        ]
        post_hits = post[
            post["review_text_combined"].str.contains(kw_lower, case=False, regex=False, na=False)
        ]

        count_pre = len(pre_hits)
        count_post = len(post_hits)

        # Ratio: post/pre (with smoothing to avoid division by zero)
        ratio = count_post / max(count_pre, 1)

        # Sample quote from post window
        sample_quote = ""
        if len(post_hits) > 0:
            text = str(post_hits.iloc[0]["review_text_combined"])
            sample_quote = text[:300].rsplit(" ", 1)[0] + "..." if len(text) > 300 else text

        results.append({
            "keyword": kw,
            "count_pre": count_pre,
            "count_post": count_post,
            "ratio": round(ratio, 2),
            "sample_quote": sample_quote,
        })

    return results
