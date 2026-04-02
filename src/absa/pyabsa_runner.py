"""PyABSA APC (Aspect Polarity Classification) wrapper.

Provides seed-guided aspect sentiment prediction using PyABSA checkpoints.
Falls back to a HuggingFace sentiment pipeline if PyABSA is incompatible
with the installed transformers version.
"""
from __future__ import annotations

import hashlib
import re
import warnings
from typing import Optional

import pandas as pd
import torch

# ---------------------------------------------------------------------------
# Compatibility patch: transformers >= 5.0 removed is_decoder from
# PreTrainedConfig. PyABSA's sa_encoder.py accesses config.is_decoder
# directly. Setting it as a class-level default on DebertaV2Config is safe
# because DeBERTa is encoder-only (is_decoder is always False).
# ---------------------------------------------------------------------------
try:
    from transformers.models.deberta_v2.configuration_deberta_v2 import DebertaV2Config
    if not hasattr(DebertaV2Config, "is_decoder"):
        DebertaV2Config.is_decoder = False
except ImportError:
    pass

# ---------------------------------------------------------------------------
# Canonical aspect synonym dictionary
# ---------------------------------------------------------------------------
ASPECT_SYNONYMS: dict[str, list[str]] = {
    "battery": [
        "battery", "battery life", "battery drain", "power", "mah",
        "power bank", "dies fast", "lasts all day",
    ],
    "camera": [
        "camera", "photo", "video", "megapixel", "lens", "selfie",
        "portrait mode", "zoom", "night mode", "picture",
    ],
    "display": [
        "display", "screen", "amoled", "oled", "lcd", "resolution",
        "brightness", "120hz", "refresh rate", "touch screen",
    ],
    "software": [
        "android", "ios", "software", "update", "app", "operating system",
        "bloatware", "ui", "interface", "firmware", "bug", "glitch",
    ],
    "build": [
        "build", "build quality", "design", "waterproof", "water resistant",
        "dust", "durable", "weight", "glass", "plastic", "premium", "metal",
        "gorilla glass", "sturdy",
    ],
    "performance": [
        "processor", "ram", "memory", "storage", "speed", "snapdragon",
        "lag", "slow", "fast", "performance", "responsive", "freeze",
        "overheat", "heats up",
    ],
    "connectivity": [
        "5g", "4g", "lte", "wifi", "wi-fi", "bluetooth", "nfc", "signal",
        "reception", "network", "gps", "cellular", "hotspot",
    ],
    "audio": [
        "speaker", "audio", "sound", "headphone", "microphone", "earpiece",
        "call quality", "volume", "dolby", "stereo",
    ],
    "charging": [
        "charger", "charging", "fast charging", "wireless charging",
        "usb-c", "usb c", "cable", "watt", "quick charge",
    ],
}

# Reverse lookup: keyword -> canonical aspect (longest match first)
_KEYWORD_TO_ASPECT: dict[str, str] = {}
for _aspect, _keywords in ASPECT_SYNONYMS.items():
    for _kw in sorted(_keywords, key=len, reverse=True):
        _KEYWORD_TO_ASPECT[_kw.lower()] = _aspect


def make_review_pk(user_id: str, parent_asin: str,
                   review_text: str, timestamp) -> str:
    """Create a stable review primary key from the EDA dedup key."""
    raw = f"{user_id}|{parent_asin}|{review_text}|{timestamp}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Aspect detection via synonym dictionary
# ---------------------------------------------------------------------------

def detect_aspects(text: str) -> list[dict]:
    """Find aspect mentions in text using the synonym dictionary.

    Returns list of dicts: {aspect, keyword, start, end} sorted by position.
    Applies longest-match-first to avoid partial overlaps.
    """
    text_lower = text.lower()
    found: list[dict] = []
    seen_spans: list[tuple[int, int]] = []

    # Sort keywords longest-first for greedy matching
    for kw, aspect in sorted(_KEYWORD_TO_ASPECT.items(),
                             key=lambda x: len(x[0]), reverse=True):
        pattern = re.compile(r"\b" + re.escape(kw) + r"\b", re.IGNORECASE)
        for m in pattern.finditer(text_lower):
            start, end = m.start(), m.end()
            # Skip if overlaps with an already-matched span
            if any(s <= start < e or s < end <= e for s, e in seen_spans):
                continue
            found.append({
                "aspect": aspect,
                "keyword": kw,
                "start": start,
                "end": end,
            })
            seen_spans.append((start, end))

    # Deduplicate: keep first mention per canonical aspect
    seen_aspects: set[str] = set()
    unique: list[dict] = []
    for hit in sorted(found, key=lambda x: x["start"]):
        if hit["aspect"] not in seen_aspects:
            unique.append(hit)
            seen_aspects.add(hit["aspect"])
    return unique


def inject_aspect_tags(text: str, aspect_hit: dict) -> str:
    """Inject [B-ASP] and [E-ASP] tags around the keyword in text.

    PyABSA APC expects the aspect term to be marked in the input.
    """
    s, e = aspect_hit["start"], aspect_hit["end"]
    return text[:s] + "$T$" + text[s:e] + "$T$" + text[e:]


# ---------------------------------------------------------------------------
# PyABSA APC inference
# ---------------------------------------------------------------------------

_CLASSIFIER = None
_PYABSA_AVAILABLE = None

SENTIMENT_MAP = {0: "negative", 1: "neutral", 2: "positive"}
SENTIMENT_SCORE_MAP = {"negative": -1.0, "neutral": 0.0, "positive": 1.0}


def _load_classifier(checkpoint: str = "english",
                     device: str = "auto") -> object | None:
    """Load PyABSA APC classifier. Returns None if incompatible."""
    global _CLASSIFIER, _PYABSA_AVAILABLE
    if _PYABSA_AVAILABLE is False:
        return None
    if _CLASSIFIER is not None:
        return _CLASSIFIER

    try:
        from pyabsa import AspectPolarityClassification as APC
        auto_dev = device == "auto"
        _CLASSIFIER = APC.SentimentClassifier(
            checkpoint, auto_device=auto_dev
        )
        _PYABSA_AVAILABLE = True
        return _CLASSIFIER
    except Exception as e:
        warnings.warn(
            f"PyABSA APC failed to load ({e}). "
            "Falling back to lexicon + HuggingFace sentiment pipeline."
        )
        _PYABSA_AVAILABLE = False
        return None


# ---------------------------------------------------------------------------
# HuggingFace fallback: sentiment classification per aspect window
# ---------------------------------------------------------------------------

_HF_PIPELINE = None


# Ternary sentiment model (positive / neutral / negative).
# If the ~500MB download is too large for your machine, switch to the lighter
# binary fallback by uncommenting the line below:
#   _HF_FALLBACK_MODEL = "distilbert-base-uncased-finetuned-sst-2-english"
# Note: the binary model CANNOT predict "neutral" -- all predictions will be
# positive or negative, which creates systematic bias in ABSA evaluation.
_HF_FALLBACK_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"


def _load_hf_fallback():
    """Load a HuggingFace sentiment analysis pipeline as fallback."""
    global _HF_PIPELINE
    if _HF_PIPELINE is not None:
        return _HF_PIPELINE

    from transformers import pipeline
    device_id = 0 if torch.cuda.is_available() else -1
    _HF_PIPELINE = pipeline(
        "sentiment-analysis",
        model=_HF_FALLBACK_MODEL,
        device=device_id,
        truncation=True,
        max_length=512,
    )
    return _HF_PIPELINE


def _extract_aspect_window(text: str, hit: dict,
                           window: int = 80) -> str:
    """Extract a text window around the aspect mention for sentiment."""
    start = max(0, hit["start"] - window)
    end = min(len(text), hit["end"] + window)
    return text[start:end]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def predict_single(text: str, checkpoint: str = "english"
                   ) -> list[dict]:
    """Predict aspect sentiments for a single review.

    Returns list of dicts:
        {canonical_aspect, keyword, sentiment_label, sentiment_score,
         confidence, source_model}
    """
    hits = detect_aspects(text)
    if not hits:
        return []

    results: list[dict] = []
    classifier = _load_classifier(checkpoint)

    if classifier is not None:
        # PyABSA APC path
        for hit in hits:
            try:
                tagged = inject_aspect_tags(text, hit)
                pred = classifier.predict(tagged, print_result=False)

                # PyABSA returns dict with 'sentiment', 'confidence', etc.
                # sentiment can be numeric (0/1/2) or string ("Negative"/"Neutral"/"Positive")
                if isinstance(pred, dict):
                    raw_sent = pred.get("sentiment", [1])[0]
                    conf = pred.get("confidence", [0.5])[0]
                elif isinstance(pred, list) and len(pred) > 0:
                    p = pred[0] if isinstance(pred[0], dict) else pred
                    raw_sent = p.get("sentiment", 1)
                    conf = p.get("confidence", 0.5)
                else:
                    raw_sent = 1
                    conf = 0.5

                # Handle both numeric IDs and string labels from PyABSA
                if isinstance(raw_sent, str):
                    label = raw_sent.lower()
                    if label not in SENTIMENT_SCORE_MAP:
                        label = "neutral"
                else:
                    label = SENTIMENT_MAP.get(raw_sent, "neutral")
                results.append({
                    "canonical_aspect": hit["aspect"],
                    "keyword": hit["keyword"],
                    "sentiment_label": label,
                    "sentiment_score": SENTIMENT_SCORE_MAP[label],
                    "confidence": float(conf),
                    "source_model": "pyabsa_apc",
                })
            except Exception:
                # Fallback for individual prediction failures
                results.append({
                    "canonical_aspect": hit["aspect"],
                    "keyword": hit["keyword"],
                    "sentiment_label": "neutral",
                    "sentiment_score": 0.0,
                    "confidence": 0.0,
                    "source_model": "pyabsa_apc_error",
                })
    else:
        # HuggingFace fallback path
        pipe = _load_hf_fallback()
        for hit in hits:
            window = _extract_aspect_window(text, hit)
            pred = pipe(window)[0]
            hf_label = pred["label"].lower()
            score = pred["score"]

            if hf_label == "positive":
                label, sent_score = "positive", score
            elif hf_label == "negative":
                label, sent_score = "negative", -score
            else:
                label, sent_score = "neutral", 0.0

            results.append({
                "canonical_aspect": hit["aspect"],
                "keyword": hit["keyword"],
                "sentiment_label": label,
                "sentiment_score": round(sent_score, 4),
                "confidence": round(score, 4),
                "source_model": "hf_sentiment_fallback",
            })

    return results


def predict_batch(texts: list[str],
                  review_metadata: Optional[pd.DataFrame] = None,
                  checkpoint: str = "english",
                  batch_size: int = 500,
                  verbose: bool = True) -> pd.DataFrame:
    """Run aspect sentiment prediction on a batch of reviews.

    Parameters
    ----------
    texts : list of review strings
    review_metadata : DataFrame with same index as texts, columns to carry
        through (review_pk, parent_asin, timestamp, split, rating, etc.)
    checkpoint : PyABSA checkpoint name
    batch_size : process this many reviews before gc.collect()
    verbose : show tqdm progress bar

    Returns
    -------
    DataFrame in long format: one row per (review, aspect) pair.
    """
    import gc
    from tqdm import tqdm

    all_rows: list[dict] = []
    iterator = enumerate(texts)
    if verbose:
        iterator = tqdm(list(iterator), desc="ABSA inference")

    for i, text in iterator:
        preds = predict_single(text, checkpoint=checkpoint)
        for pred in preds:
            row = dict(pred)
            row["_text_idx"] = i
            if review_metadata is not None:
                meta = review_metadata.iloc[i]
                for col in review_metadata.columns:
                    row[col] = meta[col]
            all_rows.append(row)

        if (i + 1) % batch_size == 0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if not all_rows:
        return pd.DataFrame()

    df = pd.DataFrame(all_rows)
    df.drop(columns=["_text_idx"], inplace=True, errors="ignore")
    return df
