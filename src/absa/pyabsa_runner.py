"""PyABSA APC (Aspect Polarity Classification) wrapper.

Provides seed-guided aspect sentiment prediction using PyABSA checkpoints.
Falls back to a HuggingFace sentiment pipeline if PyABSA is incompatible
with the installed transformers version.
"""
from __future__ import annotations

import contextlib
import hashlib
import re
import warnings
from typing import Optional

import numpy as np
import pandas as pd
import torch

# ---------------------------------------------------------------------------
# Compatibility patch: transformers >= 5.0 removed is_decoder from
# PreTrainedConfig. PyABSA's sa_encoder.py accesses config.is_decoder
# directly. Setting it as a class-level default on DebertaV2Config is safe
# because DeBERTa is encoder-only (is_decoder is always False).
# ---------------------------------------------------------------------------
try:
    from transformers.models.deberta_v2.configuration_deberta_v2 import (
        DebertaV2Config,
    )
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

# Reverse lookup: keyword -> canonical aspect.
# Sorted longest-first so greedy matching in detect_aspects() prefers
# multi-word phrases ("fast charging") over sub-phrases ("fast").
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

    # Iterate keywords longest-first so multi-word phrases (e.g. "fast charging")
    # are matched before their sub-phrases (e.g. "fast", "charging")
    for kw, aspect in sorted(_KEYWORD_TO_ASPECT.items(),
                             key=lambda x: len(x[0]), reverse=True):
        pattern = re.compile(r"\b" + re.escape(kw) + r"\b", re.IGNORECASE)
        for m in pattern.finditer(text_lower):
            start, end = m.start(), m.end()
            # Skip if this span overlaps with an already-matched keyword
            if any(s <= start < e or s < end <= e for s, e in seen_spans):
                continue
            found.append({
                "aspect": aspect,
                "keyword": kw,
                "start": start,
                "end": end,
            })
            seen_spans.append((start, end))

    # Deduplicate: if a review mentions the same canonical aspect multiple
    # times (e.g. "battery" and "battery life"), keep only the first occurrence
    seen_aspects: set[str] = set()
    unique: list[dict] = []
    for hit in sorted(found, key=lambda x: x["start"]):
        if hit["aspect"] not in seen_aspects:
            unique.append(hit)
            seen_aspects.add(hit["aspect"])
    return unique


# ---------------------------------------------------------------------------
# PyABSA 2.x aspect tag injection
# ---------------------------------------------------------------------------

ASP_BEG = "[B-ASP]"
ASP_END = "[E-ASP]"


def inject_aspect_tags(text: str, aspect_hit: dict) -> str:
    """Inject [B-ASP] and [E-ASP] tags around the keyword in text.

    PyABSA 2.x APC requires explicit aspect boundary markers so the
    model knows which token span to classify sentiment for.
    """
    s, e = aspect_hit["start"], aspect_hit["end"]
    return text[:s] + ASP_BEG + text[s:e] + ASP_END + text[e:]


# ---------------------------------------------------------------------------
# PyABSA APC inference
# ---------------------------------------------------------------------------

_CLASSIFIER = None
_PYABSA_AVAILABLE = None

# Label order matches checkpoint config: {0: Negative, 1: Neutral, 2: Positive}
SENTIMENT_MAP = {0: "negative", 1: "neutral", 2: "positive"}
SENTIMENT_SCORE_MAP = {"negative": -1.0, "neutral": 0.0, "positive": 1.0}
_LABEL_ORDER = ["negative", "neutral", "positive"]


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
# PyABSA output normalisation
# ---------------------------------------------------------------------------

def _normalize_pyabsa_output(raw: dict, expected_n: int) -> list[dict]:
    """Convert PyABSA predict() output into a stable list of dicts.

    PyABSA returns a dict-of-lists for batched input, e.g.:
        {'aspect': ['battery', 'camera'], 'sentiment': ['Negative', 'Positive'],
         'confidence': [0.96, 0.88], 'probs': [array(...), array(...)]}

    Returns one dict per prediction with: label, confidence, p_neg, p_neu, p_pos
    """
    aspects = raw.get("aspect", [])
    sentiments = raw.get("sentiment", [])
    confidences = raw.get("confidence", [])
    probs_list = raw.get("probs", [])

    n = len(sentiments)
    if n != expected_n:
        warnings.warn(
            f"PyABSA returned {n} predictions, expected {expected_n}. "
            "Padding/truncating to match."
        )

    results: list[dict] = []
    for i in range(min(n, expected_n)):
        sent = sentiments[i]
        if isinstance(sent, str):
            label = sent.lower()
        elif isinstance(sent, (int, float)):
            label = SENTIMENT_MAP.get(int(sent), "neutral")
        else:
            label = "neutral"

        conf = float(confidences[i]) if i < len(confidences) else 0.0

        # Extract class probabilities
        p_neg, p_neu, p_pos = 0.0, 0.0, 0.0
        if i < len(probs_list):
            p = probs_list[i]
            if isinstance(p, np.ndarray):
                p = p.astype(float).tolist()
            if isinstance(p, (list, tuple)) and len(p) >= 3:
                p_neg, p_neu, p_pos = float(p[0]), float(p[1]), float(p[2])

        # Regression check: if PyABSA returns "Global Sentiment", tags are broken
        aspect_name = aspects[i] if i < len(aspects) else ""
        if aspect_name == "Global Sentiment":
            warnings.warn(
                "PyABSA returned 'Global Sentiment' — aspect tags may be "
                "malformed. Check inject_aspect_tags() format."
            )

        results.append({
            "label": label,
            "confidence": conf,
            "p_neg": p_neg,
            "p_neu": p_neu,
            "p_pos": p_pos,
        })

    # Pad with neutral if PyABSA returned fewer than expected
    for _ in range(max(0, expected_n - n)):
        results.append({
            "label": "neutral", "confidence": 0.0,
            "p_neg": 0.0, "p_neu": 0.0, "p_pos": 0.0,
        })

    return results


# ---------------------------------------------------------------------------
# HuggingFace fallback: sentiment classification per aspect window
# ---------------------------------------------------------------------------

_HF_PIPELINE = None

# Ternary sentiment model (positive / neutral / negative).
_HF_FALLBACK_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"


def _load_hf_fallback():
    """Load a HuggingFace sentiment analysis pipeline as fallback."""
    global _HF_PIPELINE
    if _HF_PIPELINE is not None:
        return _HF_PIPELINE

    from transformers import pipeline
    device_id = 0 if torch.cuda.is_available() else -1
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    _HF_PIPELINE = pipeline(
        "sentiment-analysis",
        model=_HF_FALLBACK_MODEL,
        device=device_id,
        torch_dtype=dtype,
        truncation=True,
        max_length=512,
        batch_size=64,
    )
    return _HF_PIPELINE


def _extract_aspect_window(text: str, hit: dict,
                           window: int = 200) -> str:
    """Extract a text window around the aspect mention for sentiment.

    Uses 200-char window (up from 80) per multi-model review recommendation.
    Kept as legacy fallback; prefer _extract_aspect_context() for new code.
    """
    start = max(0, hit["start"] - window)
    end = min(len(text), hit["end"] + window)
    return text[start:end]


def _split_sentences(text: str) -> list[str]:
    """Split text into sentences. Uses NLTK if available, else regex fallback."""
    try:
        from nltk.tokenize import sent_tokenize
        return sent_tokenize(text)
    except (ImportError, LookupError):
        # Regex fallback: split on .!? followed by space + uppercase or end
        parts = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)
        return [p.strip() for p in parts if p.strip()]


def _extract_aspect_context(text: str, hit: dict,
                            max_chars: int = 400) -> tuple[str, dict]:
    """Extract the sentence containing the aspect keyword, plus +/-1 neighbor.

    Fixes the silent truncation problem: long reviews exceed DeBERTa's 512-token
    limit, potentially cutting off [B-ASP] tags. By extracting only the local
    sentence context, we stay within the token budget and provide more focused
    input to the model.

    Returns (context_text, adjusted_hit) where adjusted_hit has start/end
    offsets relative to context_text.
    """
    sentences = _split_sentences(text)
    if not sentences:
        return text, hit

    # Find which sentence contains the keyword by tracking character offsets
    kw_start, kw_end = hit["start"], hit["end"]
    char_offset = 0
    target_idx = 0

    for i, sent in enumerate(sentences):
        sent_start = text.find(sent, char_offset)
        if sent_start == -1:
            sent_start = char_offset
        sent_end = sent_start + len(sent)

        if sent_start <= kw_start < sent_end:
            target_idx = i
            break
        char_offset = sent_end

    # Extract target sentence +/-1 neighbor for context
    lo = max(0, target_idx - 1)
    hi = min(len(sentences), target_idx + 2)
    context_sents = sentences[lo:hi]
    context_text = " ".join(context_sents)

    # Truncate to max_chars if still too long
    if len(context_text) > max_chars:
        context_text = context_text[:max_chars]

    # Find keyword position in the context text
    kw_text = text[kw_start:kw_end]
    new_start = context_text.lower().find(kw_text.lower())
    if new_start == -1:
        # Fallback: keyword not found in context (rare edge case)
        return text, hit
    new_end = new_start + len(kw_text)

    adjusted_hit = {**hit, "start": new_start, "end": new_end}
    return context_text, adjusted_hit


# ---------------------------------------------------------------------------
# Public API — single review
# ---------------------------------------------------------------------------

def predict_single(text: str, checkpoint: str = "english",
                   allow_hf_fallback: bool = True) -> list[dict]:
    """Predict aspect sentiments for a single review.

    Returns list of dicts:
        {canonical_aspect, keyword, sentiment_label, sentiment_score,
         confidence, p_neg, p_neu, p_pos, source_model}
    """
    hits = detect_aspects(text)
    if not hits:
        return []

    results: list[dict] = []
    classifier = _load_classifier(checkpoint)

    if classifier is not None:
        # PyABSA APC path: for each detected aspect, extract sentence-level
        # context, inject [B-ASP]/[E-ASP] markers, then classify polarity
        for hit in hits:
            # Extract the sentence containing the keyword (+/- 1 neighbor)
            # to stay within DeBERTa's 512-token limit
            context, adj_hit = _extract_aspect_context(text, hit)
            # Wrap the keyword with PyABSA aspect boundary tags
            tagged = inject_aspect_tags(context, adj_hit)
            try:
                raw = classifier.predict(tagged, print_result=False)
                # Convert PyABSA's dict-of-lists output to a stable list of dicts
                parsed = _normalize_pyabsa_output(raw, expected_n=1)
                p = parsed[0]
                results.append({
                    "canonical_aspect": hit["aspect"],
                    "keyword": hit["keyword"],
                    "sentiment_label": p["label"],
                    # Continuous score: P(positive) - P(negative), range [-1, 1]
                    "sentiment_score": p["p_pos"] - p["p_neg"],
                    "confidence": p["confidence"],
                    "p_neg": p["p_neg"],
                    "p_neu": p["p_neu"],
                    "p_pos": p["p_pos"],
                    "source_model": "pyabsa_apc",
                })
            except Exception:
                results.append({
                    "canonical_aspect": hit["aspect"],
                    "keyword": hit["keyword"],
                    "sentiment_label": "neutral",
                    "sentiment_score": 0.0,
                    "confidence": 0.0,
                    "p_neg": 0.0,
                    "p_neu": 0.0,
                    "p_pos": 0.0,
                    "source_model": "pyabsa_apc_error",
                })
    elif allow_hf_fallback:
        # HuggingFace fallback: use a general sentiment model on the
        # sentence window around each aspect (less accurate than PyABSA)
        pipe = _load_hf_fallback()
        for hit in hits:
            window, _ = _extract_aspect_context(text, hit)
            pred = pipe(window)[0]
            hf_label = pred["label"].lower()
            score = pred["score"]

            if hf_label == "positive":
                label = "positive"
                p_neg, p_neu, p_pos = 0.0, 0.0, score
            elif hf_label == "negative":
                label = "negative"
                p_neg, p_neu, p_pos = score, 0.0, 0.0
            else:
                label = "neutral"
                p_neg, p_neu, p_pos = 0.0, score, 0.0

            results.append({
                "canonical_aspect": hit["aspect"],
                "keyword": hit["keyword"],
                "sentiment_label": label,
                "sentiment_score": p_pos - p_neg,
                "confidence": round(score, 4),
                "p_neg": round(p_neg, 4),
                "p_neu": round(p_neu, 4),
                "p_pos": round(p_pos, 4),
                "source_model": "hf_sentiment_fallback",
            })
    else:
        raise RuntimeError(
            "PyABSA APC failed to load and allow_hf_fallback=False"
        )

    return results


# ---------------------------------------------------------------------------
# Public API — batched inference (GPU-optimised)
# ---------------------------------------------------------------------------

def predict_batch(texts: list[str],
                  review_metadata: Optional[pd.DataFrame] = None,
                  checkpoint: str = "english",
                  infer_batch_size: int = 128,
                  allow_hf_fallback: bool = True,
                  verbose: bool = True) -> pd.DataFrame:
    """Run aspect sentiment prediction on a batch of reviews.

    Parameters
    ----------
    texts : list of review strings
    review_metadata : DataFrame with same index as texts, columns to carry
        through (review_pk, parent_asin, timestamp, split, rating, etc.)
    checkpoint : PyABSA checkpoint name
    infer_batch_size : number of aspect-pairs per GPU batch
    allow_hf_fallback : if True, use HF pipeline when PyABSA unavailable
    verbose : show tqdm progress bar

    Returns
    -------
    DataFrame in long format: one row per (review, aspect) pair.
    """
    from tqdm import tqdm

    classifier = _load_classifier(checkpoint)

    if classifier is not None:
        return _predict_batch_pyabsa(
            classifier, texts, review_metadata,
            infer_batch_size, verbose,
        )
    elif allow_hf_fallback:
        warnings.warn(
            "PyABSA APC unavailable — using HuggingFace fallback for batch."
        )
        return _predict_batch_hf_fallback(
            texts, review_metadata, infer_batch_size, verbose,
        )
    else:
        raise RuntimeError(
            "PyABSA APC failed to load and allow_hf_fallback=False"
        )


@contextlib.contextmanager
def _suppress_pyabsa_output():
    """Monkey-patch PyABSA's fprint/rprint to suppress print-based warnings.

    PyABSA's fprint() is defined as ``def fprint(..., file=sys.stdout)`` --
    the ``sys.stdout`` default is bound at **definition time**. Redirecting
    sys.stdout at runtime therefore has NO effect. We must patch the function
    references directly in the modules that import them.

    Targets (from GPT 5.4 source trace on PyABSA 2.4.2):
    - data_utils_for_inference.fprint  (the "reference sentiment" warning)
    - sentiment_classifier.fprint / .rprint  (batch summary output)
    """
    import pyabsa.tasks.AspectPolarityClassification.dataset_utils.__lcf__.data_utils_for_inference as apc_inf
    import pyabsa.tasks.AspectPolarityClassification.prediction.sentiment_classifier as apc_sc

    old_inf_fprint = apc_inf.fprint
    old_sc_fprint = apc_sc.fprint
    old_sc_rprint = apc_sc.rprint

    noop = lambda *a, **k: None
    apc_inf.fprint = noop
    apc_sc.fprint = noop
    apc_sc.rprint = noop
    try:
        yield
    finally:
        apc_inf.fprint = old_inf_fprint
        apc_sc.fprint = old_sc_fprint
        apc_sc.rprint = old_sc_rprint


def _predict_batch_pyabsa(
    classifier,
    texts: list[str],
    review_metadata: Optional[pd.DataFrame],
    infer_batch_size: int,
    verbose: bool,
) -> pd.DataFrame:
    """GPU inference via PyABSA classifier.predict().

    Tries list-batched predict() first (much faster). If batching fails
    (e.g. DeBERTa padding issues), falls back to per-item automatically.
    """
    from tqdm import tqdm

    # Phase 1: detect aspects for all reviews, build flat list of tagged inputs.
    # Each review may produce 0-9 tagged strings (one per detected aspect).
    # mapping[i] records which review (text_idx) and aspect (hit) each tagged
    # string came from, so predictions can be joined back to reviews later.
    tagged_inputs: list[str] = []
    mapping: list[dict] = []

    if verbose:
        detect_iter = tqdm(enumerate(texts), desc="Detecting aspects",
                           total=len(texts))
    else:
        detect_iter = enumerate(texts)

    for i, text in detect_iter:
        hits = detect_aspects(text)
        for hit in hits:
            context, adj_hit = _extract_aspect_context(text, hit)
            tagged_inputs.append(inject_aspect_tags(context, adj_hit))
            mapping.append({"text_idx": i, "hit": hit})

    if not tagged_inputs:
        return pd.DataFrame()

    n_pairs = len(tagged_inputs)
    if verbose:
        print(f"Total aspect-pairs to classify: {n_pairs}")

    # Phase 2: test if classifier.predict() accepts list input (much faster).
    # If batched mode fails (e.g. DeBERTa padding issues), fall back to
    # per-item inference automatically.
    use_batched = _smoke_test_batch(classifier, tagged_inputs[:4], verbose)

    if use_batched:
        all_rows = _run_batched_pyabsa(
            classifier, tagged_inputs, mapping, review_metadata,
            infer_batch_size, n_pairs, verbose,
        )
    else:
        all_rows = _run_per_item_pyabsa(
            classifier, tagged_inputs, mapping, review_metadata,
            n_pairs, verbose,
        )

    return pd.DataFrame(all_rows) if all_rows else pd.DataFrame()


def _smoke_test_batch(classifier, sample_inputs: list[str],
                      verbose: bool) -> bool:
    """Test if classifier.predict() works with a list of strings.

    PyABSA returns list[dict] for list input (one dict per merged text group).
    """
    if len(sample_inputs) < 2:
        return False
    try:
        with _suppress_pyabsa_output():
            raw = classifier.predict(sample_inputs, print_result=False)
        # List input -> list[dict] return
        if isinstance(raw, list) and len(raw) > 0 and isinstance(raw[0], dict):
            total_preds = sum(len(r.get("sentiment", [])) for r in raw)
            if total_preds >= len(sample_inputs):
                if verbose:
                    print(f"Batched PyABSA predict() works "
                          f"({total_preds} predictions from "
                          f"{len(sample_inputs)} inputs). Using batched mode.")
                return True
        if verbose:
            print("Batched predict() returned unexpected format. "
                  "Falling back to per-item.")
        return False
    except Exception as e:
        if verbose:
            print(f"Batched predict() failed ({e}). Falling back to per-item.")
        return False


def _run_batched_pyabsa(
    classifier,
    tagged_inputs: list[str],
    mapping: list[dict],
    review_metadata: Optional[pd.DataFrame],
    infer_batch_size: int,
    n_pairs: int,
    verbose: bool,
) -> list[dict]:
    """Batched inference -- pass chunks of tagged strings to predict().

    PyABSA returns list[dict] where each dict may contain multiple aspects
    (due to merge_results). We flatten all predictions and map them back.
    """
    from tqdm import tqdm

    all_rows: list[dict] = []
    n_batches = (n_pairs + infer_batch_size - 1) // infer_batch_size

    batch_iter = range(n_batches)
    if verbose:
        batch_iter = tqdm(batch_iter, desc="PyABSA batched inference",
                          total=n_batches)

    with torch.inference_mode(), _suppress_pyabsa_output():
        for batch_idx in batch_iter:
            start = batch_idx * infer_batch_size
            end = min(start + infer_batch_size, n_pairs)
            batch_tagged = tagged_inputs[start:end]
            batch_mapping = mapping[start:end]

            try:
                raw = classifier.predict(batch_tagged, print_result=False)
                # PyABSA's merge_results groups predictions by text, so raw is
                # list[dict] where each dict may contain multiple aspect results.
                # Flatten to one prediction per tagged input.
                flat_preds: list[dict] = []
                if isinstance(raw, list):
                    for r in raw:
                        n_asp = len(r.get("sentiment", []))
                        parsed = _normalize_pyabsa_output(r, expected_n=n_asp)
                        flat_preds.extend(parsed)
                else:
                    # Single dict (shouldn't happen but be safe)
                    n_asp = len(raw.get("sentiment", []))
                    parsed = _normalize_pyabsa_output(raw, expected_n=n_asp)
                    flat_preds.extend(parsed)
            except Exception:
                flat_preds = [
                    {"label": "neutral", "confidence": 0.0,
                     "p_neg": 0.0, "p_neu": 0.0, "p_pos": 0.0}
                ] * len(batch_tagged)

            # PyABSA's merge_results can collapse identical texts, producing
            # fewer predictions than inputs. Pad with neutral so zip() below
            # doesn't silently drop the tail.
            while len(flat_preds) < len(batch_mapping):
                flat_preds.append(
                    {"label": "neutral", "confidence": 0.0,
                     "p_neg": 0.0, "p_neu": 0.0, "p_pos": 0.0}
                )

            for p, meta in zip(flat_preds[:len(batch_mapping)], batch_mapping):
                # Heuristic: zero-confidence neutral usually means PyABSA
                # failed silently (e.g. malformed tags). Flag as error.
                is_error = p["confidence"] == 0.0 and p["label"] == "neutral"
                row = {
                    "canonical_aspect": meta["hit"]["aspect"],
                    "keyword": meta["hit"]["keyword"],
                    "sentiment_label": p["label"],
                    "sentiment_score": p["p_pos"] - p["p_neg"],
                    "confidence": p["confidence"],
                    "p_neg": p["p_neg"],
                    "p_neu": p["p_neu"],
                    "p_pos": p["p_pos"],
                    "source_model": "pyabsa_apc_error" if is_error else "pyabsa_apc",
                }
                if review_metadata is not None:
                    meta_row = review_metadata.iloc[meta["text_idx"]]
                    for col in review_metadata.columns:
                        row[col] = meta_row[col]
                all_rows.append(row)

    return all_rows


def _run_per_item_pyabsa(
    classifier,
    tagged_inputs: list[str],
    mapping: list[dict],
    review_metadata: Optional[pd.DataFrame],
    n_pairs: int,
    verbose: bool,
) -> list[dict]:
    """Per-item fallback when batched predict() is not available."""
    from tqdm import tqdm

    all_rows: list[dict] = []

    pair_iter = range(n_pairs)
    if verbose:
        pair_iter = tqdm(pair_iter, desc="PyABSA APC inference (per-item)",
                         total=n_pairs)

    with torch.inference_mode(), _suppress_pyabsa_output():
        for idx in pair_iter:
            tagged = tagged_inputs[idx]
            meta = mapping[idx]
            is_error = False

            try:
                raw = classifier.predict(tagged, print_result=False)
                parsed = _normalize_pyabsa_output(raw, expected_n=1)
                p = parsed[0]
            except Exception:
                p = {
                    "label": "neutral", "confidence": 0.0,
                    "p_neg": 0.0, "p_neu": 0.0, "p_pos": 0.0,
                }
                is_error = True

            row = {
                "canonical_aspect": meta["hit"]["aspect"],
                "keyword": meta["hit"]["keyword"],
                "sentiment_label": p["label"],
                "sentiment_score": p["p_pos"] - p["p_neg"],
                "confidence": p["confidence"],
                "p_neg": p["p_neg"],
                "p_neu": p["p_neu"],
                "p_pos": p["p_pos"],
                "source_model": "pyabsa_apc_error" if is_error else "pyabsa_apc",
            }
            if review_metadata is not None:
                meta_row = review_metadata.iloc[meta["text_idx"]]
                for col in review_metadata.columns:
                    row[col] = meta_row[col]
            all_rows.append(row)

    return all_rows


def _predict_batch_hf_fallback(
    texts: list[str],
    review_metadata: Optional[pd.DataFrame],
    infer_batch_size: int,
    verbose: bool,
) -> pd.DataFrame:
    """Batched inference via HuggingFace pipeline (fallback path)."""
    from tqdm import tqdm

    pipe = _load_hf_fallback()

    # Phase 1: detect aspects, build flat list of windows
    windows: list[str] = []
    mapping: list[dict] = []

    for i, text in enumerate(texts):
        hits = detect_aspects(text)
        for hit in hits:
            context, _ = _extract_aspect_context(text, hit)
            windows.append(context)
            mapping.append({"text_idx": i, "hit": hit})

    if not windows:
        return pd.DataFrame()

    # Phase 2: batched HF pipeline inference
    all_rows: list[dict] = []
    n_pairs = len(windows)
    n_batches = (n_pairs + infer_batch_size - 1) // infer_batch_size

    batch_iter = range(n_batches)
    if verbose:
        batch_iter = tqdm(batch_iter, desc="HF fallback batched inference",
                          total=n_batches)

    for batch_idx in batch_iter:
        start = batch_idx * infer_batch_size
        end = min(start + infer_batch_size, n_pairs)
        batch_windows = windows[start:end]
        batch_mapping = mapping[start:end]

        preds = pipe(batch_windows)

        for meta, pred in zip(batch_mapping, preds):
            text_idx = meta["text_idx"]
            hit = meta["hit"]
            hf_label = pred["label"].lower()
            score = pred["score"]

            if hf_label == "positive":
                label = "positive"
                p_neg, p_neu, p_pos = 0.0, 0.0, score
            elif hf_label == "negative":
                label = "negative"
                p_neg, p_neu, p_pos = score, 0.0, 0.0
            else:
                label = "neutral"
                p_neg, p_neu, p_pos = 0.0, score, 0.0

            row = {
                "canonical_aspect": hit["aspect"],
                "keyword": hit["keyword"],
                "sentiment_label": label,
                "sentiment_score": round(p_pos - p_neg, 4),
                "confidence": round(score, 4),
                "p_neg": round(p_neg, 4),
                "p_neu": round(p_neu, 4),
                "p_pos": round(p_pos, 4),
                "source_model": "hf_sentiment_fallback",
            }
            if review_metadata is not None:
                meta_row = review_metadata.iloc[text_idx]
                for col in review_metadata.columns:
                    row[col] = meta_row[col]
            all_rows.append(row)

    return pd.DataFrame(all_rows) if all_rows else pd.DataFrame()
