"""TF-IDF + Logistic Regression baseline for aspect-sentiment classification.

Architecture (multi-model consensus):
    - TF-IDF on review_text (word 1-2 grams + char_wb 3-5 grams)
    - One-hot encoding of the canonical aspect (9 dims)
    - Concatenated sparse features -> single LogisticRegression
    - Labels: {none, positive, negative, neutral}

This is a review-aspect pair classifier: for each review, we create one
instance per canonical aspect. The label is the gold sentiment if the
aspect is present, or "none" if absent.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
)

from src.absa.pyabsa_runner import ASPECT_SYNONYMS, detect_aspects
from src.utils import MODELS_DIR

# 9 canonical smartphone aspects (alphabetically sorted for consistent ordering)
CANONICAL_ASPECTS = sorted(ASPECT_SYNONYMS.keys())
# Label space: "none" = aspect not present, others = sentiment polarity
LABELS = ["none", "positive", "negative", "neutral"]
# Artefacts saved/loaded by save()/load()
_MODEL_FILES = ("tfidf_word.joblib", "tfidf_char.joblib", "clf.joblib")


def _sha256(filepath: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with filepath.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def build_pair_dataset(
    texts: list[str],
    gold_labels: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Create (review_idx, aspect, label) pairs for all reviews x aspects.

    Parameters
    ----------
    texts : review text strings
    gold_labels : DataFrame with columns [review_idx, canonical_aspect,
        sentiment_label]. If None, labels are inferred from lexicon detection
        (aspect present -> "neutral", absent -> "none"). Used for training
        only when gold labels are unavailable.

    Returns
    -------
    DataFrame with columns: review_idx, review_text, canonical_aspect, label
    """
    rows: list[dict] = []

    if gold_labels is not None:
        # Build lookup: (review_idx, aspect) -> sentiment
        gold_lookup: dict[tuple[int, str], str] = {}
        for _, row in gold_labels.iterrows():
            key = (int(row["review_idx"]), row["canonical_aspect"])
            gold_lookup[key] = row["sentiment_label"]

    # Pair expansion: each review generates 9 rows (one per canonical aspect).
    # This lets a single classifier handle all aspects via the one-hot feature.
    for i, text in enumerate(texts):
        for aspect in CANONICAL_ASPECTS:
            if gold_labels is not None:
                label = gold_lookup.get((i, aspect), "none")
            else:
                # No gold labels: use synonym-dictionary detection (detect_aspects)
                # to infer which aspects are mentioned in this review
                hits = detect_aspects(text)
                hit_aspects = {h["aspect"] for h in hits}
                label = "neutral" if aspect in hit_aspects else "none"
            rows.append({
                "review_idx": i,
                "review_text": text,
                "canonical_aspect": aspect,
                "label": label,
            })

    return pd.DataFrame(rows)


class TfidfAspectClassifier:
    """TF-IDF + one-hot aspect + Logistic Regression pair classifier."""

    def __init__(self, max_features: int = 10000):
        # Word 1-2 grams: captures phrases like "battery life", "fast charging"
        self.tfidf_word = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            max_features=max_features,
            sublinear_tf=True,
            strip_accents="unicode",
        )
        # Char 3-5 grams: captures morphological patterns and misspellings
        self.tfidf_char = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            max_features=max_features // 2,
            sublinear_tf=True,
            strip_accents="unicode",
        )
        self.clf: Optional[LogisticRegression] = None
        # Maps aspect name -> column index for one-hot encoding
        self.aspect_to_idx = {a: i for i, a in enumerate(CANONICAL_ASPECTS)}
        self._is_fitted = False

    def _build_features(self, texts: list[str],
                        aspects: list[str],
                        fit: bool = False) -> csr_matrix:
        """Build sparse feature matrix: TF-IDF(text) || one-hot(aspect)."""
        # Extract word-level and character-level TF-IDF features from text
        if fit:
            X_word = self.tfidf_word.fit_transform(texts)
            X_char = self.tfidf_char.fit_transform(texts)
        else:
            X_word = self.tfidf_word.transform(texts)
            X_char = self.tfidf_char.transform(texts)

        # One-hot encode the aspect so the classifier knows which aspect
        # this row is predicting sentiment for (9-dim binary vector)
        n = len(aspects)
        aspect_matrix = np.zeros((n, len(CANONICAL_ASPECTS)), dtype=np.float32)
        for i, asp in enumerate(aspects):
            if asp in self.aspect_to_idx:
                aspect_matrix[i, self.aspect_to_idx[asp]] = 1.0

        # Concatenate: [word TF-IDF | char TF-IDF | aspect one-hot] -> single sparse matrix
        return hstack([X_word, X_char, csr_matrix(aspect_matrix)])

    def train(self, texts: list[str], aspects: list[str],
              labels: list[str], val_texts: Optional[list[str]] = None,
              val_aspects: Optional[list[str]] = None,
              val_labels: Optional[list[str]] = None) -> dict:
        """Train the classifier, optionally tuning C on validation data.

        Returns dict with training metrics.
        """
        X_train = self._build_features(texts, aspects, fit=True)
        y_train = np.array(labels)

        if val_texts is not None and val_labels is not None:
            # Transform validation data using already-fitted TF-IDF vocabularies
            X_val = self._build_features(val_texts, val_aspects, fit=False)
            y_val = np.array(val_labels)

            # Manual grid search over regularisation strength C.
            # Uses a simple loop instead of GridSearchCV because the
            # validation set is already separated (no need for CV splits).
            best_f1, best_C = -1, 1.0
            for C in [0.01, 0.1, 1.0, 10.0, 100.0]:
                lr = LogisticRegression(
                    C=C, class_weight="balanced", max_iter=1000,
                    solver="lbfgs",
                    random_state=42,
                )
                lr.fit(X_train, y_train)
                y_pred = lr.predict(X_val)
                f1 = f1_score(y_val, y_pred, average="macro",
                              zero_division=0)
                if f1 > best_f1:
                    best_f1 = f1
                    best_C = C

            self.clf = LogisticRegression(
                C=best_C, class_weight="balanced", max_iter=1000,
                solver="lbfgs",
                random_state=42,
            )
            self.clf.fit(X_train, y_train)
            self._is_fitted = True
            return {"best_C": best_C, "val_macro_f1": round(best_f1, 4)}
        else:
            self.clf = LogisticRegression(
                C=1.0, class_weight="balanced", max_iter=1000,
                solver="lbfgs",
                random_state=42,
            )
            self.clf.fit(X_train, y_train)
            self._is_fitted = True
            return {"C": 1.0}

    def predict(self, texts: list[str],
                aspects: list[str]) -> list[dict]:
        """Predict sentiment for (text, aspect) pairs.

        Returns list of dicts with: canonical_aspect, sentiment_label,
        sentiment_score, confidence, source_model.
        """
        assert self._is_fitted, "Model not trained. Call train() first."
        X = self._build_features(texts, aspects, fit=False)
        y_pred = self.clf.predict(X)
        y_proba = self.clf.predict_proba(X)

        # Discrete sentiment -> numeric score for downstream aggregation
        score_map = {"none": 0.0, "positive": 1.0,
                     "negative": -1.0, "neutral": 0.0}
        # Map class names to probability column indices so we can extract
        # per-class probabilities by name (sklearn orders classes alphabetically)
        class_to_idx = {cls: j for j, cls in enumerate(self.clf.classes_)}
        results: list[dict] = []
        for i, (aspect, label) in enumerate(zip(aspects, y_pred)):
            conf = float(y_proba[i].max())
            proba = y_proba[i]
            p_neg = float(proba[class_to_idx["negative"]]) if "negative" in class_to_idx else 0.0
            p_neu = float(proba[class_to_idx["neutral"]]) if "neutral" in class_to_idx else 0.0
            p_pos = float(proba[class_to_idx["positive"]]) if "positive" in class_to_idx else 0.0
            results.append({
                "canonical_aspect": aspect,
                "sentiment_label": label,
                "sentiment_score": score_map.get(label, 0.0),
                "confidence": round(conf, 4),
                "p_neg": round(p_neg, 4),
                "p_neu": round(p_neu, 4),
                "p_pos": round(p_pos, 4),
                "source_model": "tfidf_lr",
            })
        return results

    def evaluate(self, texts: list[str], aspects: list[str],
                 labels: list[str],
                 exclude_none: bool = True) -> dict:
        """Evaluate on a labelled test set.

        Parameters
        ----------
        exclude_none : if True, compute aspect-sentiment metrics only on
            instances where gold label != "none" (i.e., aspect is present).
            This gives per-aspect sentiment F1, not detection F1.

        Returns dict with classification_report, confusion_matrix,
        per_aspect_f1, macro_f1.
        """
        assert self._is_fitted, "Model not trained. Call train() first."
        X = self._build_features(texts, aspects, fit=False)
        y_pred = self.clf.predict(X)
        y_true = np.array(labels)

        if exclude_none:
            mask = y_true != "none"
            y_true_filtered = y_true[mask]
            y_pred_filtered = y_pred[mask]
        else:
            y_true_filtered = y_true
            y_pred_filtered = y_pred

        report = classification_report(
            y_true_filtered, y_pred_filtered,
            output_dict=True, zero_division=0,
        )
        cm = confusion_matrix(
            y_true_filtered, y_pred_filtered,
            labels=[l for l in LABELS if l != "none"] if exclude_none
            else LABELS,
        )

        # Per-aspect F1: compute macro F1 over sentiment labels only (excluding
        # "none") for each canonical aspect independently. This shows which
        # aspects the classifier handles well vs. poorly.
        _sentiment_labels = ["positive", "negative", "neutral"]
        aspects_arr = np.array(aspects)
        per_aspect_f1: dict[str, float] = {}
        for asp in CANONICAL_ASPECTS:
            # Mask to rows belonging to this aspect
            asp_mask = aspects_arr == asp
            if exclude_none:
                # Further restrict to rows where aspect is actually present
                asp_mask = asp_mask & (y_true != "none")
            if asp_mask.sum() == 0:
                per_aspect_f1[asp] = float("nan")
                continue
            per_aspect_f1[asp] = round(f1_score(
                y_true[asp_mask], y_pred[asp_mask],
                labels=_sentiment_labels,
                average="macro", zero_division=0,
            ), 4)

        macro_f1 = round(f1_score(
            y_true_filtered, y_pred_filtered,
            labels=_sentiment_labels,
            average="macro", zero_division=0,
        ), 4)

        return {
            "classification_report": report,
            "confusion_matrix": cm.tolist(),
            "per_aspect_f1": per_aspect_f1,
            "macro_f1": macro_f1,
        }

    def _resolve_model_dir(self, path: Path, *, must_exist: bool) -> Path:
        """Resolve and validate that *path* is inside MODELS_DIR."""
        resolved = Path(path).resolve(strict=must_exist)
        allowed = MODELS_DIR.resolve()
        try:
            resolved.relative_to(allowed)
        except ValueError:
            raise ValueError(
                f"Model path must be inside {allowed}, got: {resolved}"
            )
        return resolved

    def save(self, path: Path):
        """Save fitted model to disk."""
        path = self._resolve_model_dir(path, must_exist=False)
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.tfidf_word, path / "tfidf_word.joblib")
        joblib.dump(self.tfidf_char, path / "tfidf_char.joblib")
        joblib.dump(self.clf, path / "clf.joblib")
        with open(path / "config.json", "w", encoding="utf-8") as f:
            json.dump({
                "aspects": CANONICAL_ASPECTS,
                "labels": LABELS,
                "sha256": {name: _sha256(path / name) for name in _MODEL_FILES},
            }, f, indent=2, sort_keys=True)

    def load(self, path: Path):
        """Load a saved model from disk."""
        path = self._resolve_model_dir(path, must_exist=True)

        config_path = path / "config.json"
        if not config_path.is_file() or config_path.is_symlink():
            raise ValueError(f"Missing or invalid config: {config_path}")
        with config_path.open("r", encoding="utf-8") as f:
            config = json.load(f)

        if config.get("aspects") != CANONICAL_ASPECTS:
            raise ValueError("Saved model aspects do not match current code")
        if config.get("labels") != LABELS:
            raise ValueError("Saved model labels do not match current code")

        expected_hashes = config.get("sha256")
        if not isinstance(expected_hashes, dict):
            raise ValueError(
                "Model missing integrity hashes — re-save with current code"
            )

        for name in _MODEL_FILES:
            fp = path / name
            if not fp.is_file() or fp.is_symlink():
                raise ValueError(f"Missing or invalid model file: {fp}")
            if expected_hashes.get(name) != _sha256(fp):
                raise ValueError(f"Integrity check failed for {fp}")

        self.tfidf_word = joblib.load(path / "tfidf_word.joblib")
        self.tfidf_char = joblib.load(path / "tfidf_char.joblib")
        self.clf = joblib.load(path / "clf.joblib")
        self._is_fitted = True
