# Phase 1: Aspect-Based Sentiment Analysis (ABSA) -- Team Guide

> Last updated: 2 April 2026
> Author: Alex (M1 Data Lead)
> Reviewed by: Claude Opus 4.6, GPT 5.4, Gemini 3.1 Pro

---

## 1. Overview

Phase 1 extracts **per-aspect sentiment** from smartphone review text. Every review is scanned for mentions of 9 canonical aspects (battery, camera, display, etc.), and each mention is classified as positive, negative, or neutral. These aspect-sentiment scores become the multivariate input for Phase 2 (temporal aggregation) and Phase 3 (drift detection with LSTM-AE, PELT, CUSUM).

Two models are compared:

| Model | Type | Macro F1 | Notes |
|-------|------|----------|-------|
| **HuggingFace RoBERTa** (DL) | twitter-roberta-base-sentiment-latest | 0.533 | Zero-shot, no fine-tuning |
| **TF-IDF + Logistic Regression** (ML) | Word+char n-grams, one-hot aspect | 0.391 | Trained on star-rating proxy labels |

**Important:** The DL model is a HuggingFace fallback, not PyABSA APC. PyABSA failed to load due to a transformers 5.x incompatibility. The DeBERTa monkey-patch exists but is unproven in practice. See Section 8 for details.

---

## 2. Pipeline Flow

The notebook `notebooks/01_absa.ipynb` runs end-to-end in 29 cells:

| Section | Cells | What it does |
|---------|-------|-------------|
| **Setup** | 0--2 | Imports, GPU detection (RTX 5070 Ti), load canonical aspects |
| **Data Loading** | 3--6 | Load 312,100 reviews from Phase 0 parquet, filter to 146,669 dense-product reviews (331 products), verify 5 case-study ASINs |
| **Lexicon Pilot** | 7--8 | Manually inspect 20 reviews to validate the aspect synonym dictionary |
| **DL Pilot** | 9--11 | Run HF sentiment on 50 reviews, sanity-check against star ratings |
| **Gold Labels** | 12--15 | Generate candidate set, create pseudo-labels, load 130 gold-labelled reviews (star-rating proxies) |
| **DL Evaluation** | 16--18 | Run DL on 130 gold reviews, classification report, per-aspect F1, error analysis |
| **TF-IDF Baseline** | 19--23 | Build training pairs (45K), train TF-IDF+LR with grid search, evaluate, model comparison |
| **Full Inference** | 24--27 | Run DL on all 146,669 reviews (~30 min), run TF-IDF+LR, combine and export |
| **Summary** | 28 | Phase 1 summary |

---

## 3. Model Architecture

### DL: HuggingFace Sentiment Fallback

- **Model:** `cardiffnlp/twitter-roberta-base-sentiment-latest` (RoBERTa fine-tuned on ~124M tweets, ternary: positive/neutral/negative)
- **Strategy:** For each detected aspect, extract an 80-character window around the keyword, classify the window's sentiment
- **Runs on GPU:** Yes (CUDA device 0)
- **Source:** `src/absa/pyabsa_runner.py`, lines 191--306

### ML: TF-IDF + Logistic Regression

- **Features:** TF-IDF word (1-2 grams, 10K features) + TF-IDF char (3-5 grams, 5K features) + one-hot aspect encoding (9 dims)
- **Classifier:** Single LogisticRegression (balanced class weights, C=10.0 via grid search)
- **Labels:** {none, positive, negative, neutral} -- "none" means aspect not mentioned
- **Source:** `src/absa/tfidf_baseline.py`

---

## 4. Aspect Taxonomy (9 Canonical Aspects)

Each aspect has a curated synonym list used for regex-based detection (longest-match-first to avoid overlaps):

| Aspect | Key Synonyms | Gold Annotations |
|--------|-------------|-----------------|
| battery | battery, battery life, power, mah, dies fast | 63 |
| camera | camera, photo, video, selfie, night mode | 15 |
| display | display, screen, amoled, resolution, brightness | 34 |
| software | android, ios, update, app, bug, glitch | 15 |
| build | build quality, design, waterproof, gorilla glass | 6 |
| performance | processor, ram, speed, lag, freeze, overheat | 32 |
| connectivity | 5g, 4g, wifi, bluetooth, signal, gps | 10 |
| audio | speaker, sound, headphone, microphone, call quality | 23 |
| charging | charger, fast charging, wireless charging, usb-c | 13 |

**Defined in:** `src/absa/pyabsa_runner.py`, `ASPECT_SYNONYMS` dict (lines 33--72)

---

## 5. Evaluation Strategy

### What was done

- 130 reviews were sampled and "labelled" using **star-rating proxies**:
  - 1--2 stars -> negative
  - 3 stars -> neutral
  - 4--5 stars -> positive
- Both models were evaluated against these proxy labels
- Per-aspect F1, macro F1, Spearman correlation with star rating were computed

### Results at a glance

| Metric | DL (HF RoBERTa) | ML (TF-IDF+LR) |
|--------|-----------------|-----------------|
| Macro F1 | 0.533 | 0.391 |
| Positive F1 | 0.64 | 0.53 |
| Negative F1 | 0.63 | 0.50 |
| Neutral F1 | 0.33 | 0.00 |
| Spearman rho | 0.716 (p<0.001) | -- |

**Per-aspect F1 (DL / ML):**

| Aspect | DL F1 | ML F1 | DL Wins? |
|--------|-------|-------|----------|
| audio | 0.453 | 0.575 | No |
| battery | 0.562 | 0.414 | Yes |
| build | 0.722 | 0.000 | Yes* |
| camera | 0.339 | 0.556 | No |
| charging | 0.637 | 0.167 | Yes |
| connectivity | 0.350 | 0.000 | Yes |
| display | 0.602 | 0.325 | Yes |
| performance | 0.470 | 0.417 | Yes |
| software | 0.508 | 0.000 | Yes |

*Build F1=0.722 on only 6 samples -- statistically unreliable.

---

## 6. Results & Output Files

| File | Location | Description |
|------|----------|-------------|
| DL predictions | `results/absa/dl_predictions.csv` | Long-format: one row per (review, aspect) with sentiment |
| LR predictions | `results/absa/lr_predictions.csv` | Same format for TF-IDF+LR |
| Metrics | `results/absa/metrics.json` | Per-aspect F1, macro F1, Spearman for both models |
| Confusion matrices | `results/absa/dl_confusion_matrix.png`, `lr_confusion_matrix.png` | Visual |
| Model comparison | `results/absa/model_comparison.png` | Side-by-side bar chart |
| Case study coverage | `results/absa/case_study_coverage.png` | Temporal coverage of 5 ASINs |
| Gold label dist | `results/absa/gold_label_distribution.png` | Label balance |
| TF-IDF+LR model | `models/absa/tfidf_lr/` | clf.joblib, tfidf_word.joblib, tfidf_char.joblib, config.json |
| PyABSA checkpoints | `checkpoints/` | FAST-LSA-T-V2 APC + FAST-LCF-ATEPC (Git LFS) |

---

## 7. Label Status & Human Annotation Guide

### CURRENT STATE: NO HUMAN ANNOTATION HAS BEEN DONE

All "gold" labels are **star-rating proxies**. This is a placeholder, not a final evaluation. The metrics above are **approximate** and will change once real human labels exist.

### Why proxy labels are problematic

Star ratings are **review-level**, not **aspect-level**. Consider this real example:

> "Great camera, but the battery dies after 2 hours." (3 stars)

The proxy label for BOTH aspects is "neutral" (3 stars). But the true labels are:
- camera: **positive**
- battery: **negative**

This means:
- The DL model gets **penalised** for correctly reading "battery dies" as negative
- Neutral recall is artificially low (22%) because 3-star reviews are rarely truly neutral -- they're mixed polarity
- The "36% DL advantage" over TF-IDF+LR may be inflated (GPT 5.4 found the two models may be evaluated on different-sized test sets)

### What needs to be done

**Manual annotation of 400+ (review, aspect, sentiment) triplets.** This is required for the project to have credible evaluation metrics.

**Annotation protocol:**
1. Sample from the **test split only** (reviews from 2023+)
2. Minimum **50 annotations per aspect** (currently: battery=63, camera=15, build=6 -- very unbalanced)
3. Each annotator reads the review and labels each detected aspect as positive/negative/neutral
4. Use at least 2 annotators on a subset (~100 reviews) to compute inter-annotator agreement (Cohen's kappa)
5. Resolve disagreements via discussion or majority vote

**Suggested workflow to save time:**
- Use the DL model's predictions as **pre-labels** (auto-fill, then human-correct)
- Focus on aspects where DL performed worst: camera (F1=0.34), connectivity (F1=0.35)
- Aim for ~50 per aspect = 450 total triplets minimum

**Expected impact:**
- True per-aspect F1 will likely differ significantly from proxy-based numbers
- The neutral class will likely perform better once properly labelled
- The DL vs ML gap may narrow or widen -- we don't know until we have real labels

---

## 8. Code & Pipeline Corrections

### DeBERTa Compatibility Monkey-Patch

`transformers >= 5.0` removed `is_decoder` from `PreTrainedConfig`. PyABSA's `sa_encoder.py` accesses `config.is_decoder` directly, causing a crash. The fix adds a class-level default:

```python
# src/absa/pyabsa_runner.py, lines 22-28
from transformers.models.deberta_v2.configuration_deberta_v2 import DebertaV2Config
if not hasattr(DebertaV2Config, "is_decoder"):
    DebertaV2Config.is_decoder = False
```

This is safe because DeBERTa is encoder-only (`is_decoder` is always `False`). However, PyABSA still fails to load in the current environment, so the HF fallback is used instead. **The patch is untested in practice.**

### Multi-Model Review Findings (Claude + GPT 5.4 + Gemini 3.1 Pro)

The following issues were identified during collaborative review:

1. **Evaluation protocol mismatch** (GPT): DL metrics are computed on all 217 proxy triplets, while LR metrics use a different 61-example test split. The "36% advantage" is not an apples-to-apples comparison.
2. **Aspect window too small** (Gemini): The 80-character window around aspect keywords may miss sentiment words that appear further away. Recommend increasing to 200+ chars or full sentence.
3. **TF-IDF baseline can't do true ABSA** (Gemini): Whole-review TF-IDF + one-hot aspect can't link specific sentiment words to specific aspects. This is an architectural limitation, not a tuning problem.
4. **Combined export double-count risk** (GPT): If Phase 2 doesn't filter by `source_model`, every review-aspect pair will be counted twice (once for DL, once for LR).
5. **Score semantics differ** (GPT): DL `sentiment_score` is signed confidence (varies), LR `sentiment_score` is ordinal {-1, 0, 1}. Phase 2 must not mix them.

### 9 Statistical Fixes from EDA Review (commit 12ee350)

The prior notebook (00_eda.ipynb) had 9 issues fixed during multi-model review, including BH-FDR correction for multiple testing, proper effect size thresholds, and density filter criteria. These propagate correct data into Phase 1.

---

## 9. Source Code Guide

### `src/absa/pyabsa_runner.py` (359 lines)

| Function | Lines | Purpose |
|----------|-------|---------|
| `ASPECT_SYNONYMS` | 33--72 | 9-aspect synonym dictionary |
| `detect_aspects(text)` | 92--126 | Regex longest-match-first aspect detection |
| `inject_aspect_tags(text, hit)` | 129--135 | Wrap keyword with `$T$...$T$` for PyABSA |
| `_load_classifier(checkpoint)` | 149--172 | Lazy-load PyABSA APC (returns None if incompatible) |
| `_load_hf_fallback()` | 191--206 | Lazy-load HF sentiment pipeline on GPU |
| `_extract_aspect_window(text, hit)` | 209--214 | Extract 80-char context around aspect |
| `predict_single(text)` | 221--306 | Main API: predict aspect sentiments for one review |
| `predict_batch(texts, metadata)` | 309--358 | Batch inference with gc.collect() every 500 |
| `make_review_pk(...)` | 81--85 | SHA256-based review primary key |

### `src/absa/tfidf_baseline.py` (335 lines)

| Class/Function | Lines | Purpose |
|----------------|-------|---------|
| `build_pair_dataset(texts, gold_labels)` | 50--93 | Create (review, aspect, label) pairs |
| `TfidfAspectClassifier.__init__` | 99--116 | Word + char TF-IDF + one-hot aspect |
| `.train(texts, aspects, labels, ...)` | 138--185 | Grid search over C, fit on train |
| `.predict(texts, aspects)` | 187--211 | Predict with confidence scores |
| `.evaluate(texts, aspects, labels)` | 213--275 | Classification report + per-aspect F1 |
| `.save(path)` / `.load(path)` | 289--334 | Joblib + SHA256 integrity checks |

---

## 10. Output Schema for Phase 2

Each CSV row represents one (review, aspect) prediction:

| Column | Type | Example | Notes |
|--------|------|---------|-------|
| review_pk | str | `a3f7b2c1e9d0...` | SHA256 hash, unique per review |
| parent_asin | str | `B019BX7F86` | Product identifier |
| timestamp | datetime | `2019-03-15` | Review date |
| split | str | `train` | train/val/test |
| rating | int | 4 | Original star rating |
| canonical_aspect | str | `battery` | One of 9 aspects |
| keyword | str | `battery life` | The synonym that was matched |
| sentiment_label | str | `positive` | positive/negative/neutral |
| sentiment_score | float | 0.92 | Signed confidence (DL) or ordinal (LR) |
| confidence | float | 0.92 | Model confidence |
| source_model | str | `hf_sentiment_fallback` | Which model produced this |

**Phase 2 must:**
- Filter by `source_model` (pick ONE model, don't mix)
- Average sentiment per review per aspect BEFORE averaging per window (avoid one verbose reviewer dominating)
- Handle missing aspects (impute or forward-fill)

---

## 11. Known Limitations

1. **Proxy labels only** -- all metrics are approximate until human annotation is done
2. **HF fallback, not PyABSA** -- the "DL" model is a generic sentiment classifier, not a true ABSA model
3. **80-char aspect window** -- may miss distant sentiment words
4. **Noisy synonyms** -- generic words like "fast", "slow", "app", "design" may trigger false positives
5. **First mention only** -- if a review mentions "battery" three times with different sentiments, only the first is kept
6. **Neutral class is weak** -- 22% recall, partly due to proxy label definition
7. **Small gold set** -- 130 reviews, some aspects have <10 samples (build=6)
8. **Not true ABSA for TF-IDF** -- the baseline can't link sentiment to specific aspects (architectural limitation)

---

## 12. GPU Optimization Notes

### Current state
- Cell 25 (full DL inference on 146,669 reviews): **~30 minutes**
- `predict_single()` called in a loop, one review at a time
- `gc.collect()` + `torch.cuda.empty_cache()` every 500 reviews (actually hurts GPU throughput)

### Recommended optimizations (multi-model consensus)

1. **Batch the HF pipeline** (highest impact):
   - Pre-compute all `(review, aspect, window)` tuples first
   - Pass the full list to HF pipeline with `batch_size=64-256`
   - Estimated speedup: **4--15x**

2. **Remove cache clearing from inner loop:**
   - Delete `gc.collect()` and `torch.cuda.empty_cache()` from `predict_batch()`
   - These halt the GPU caching allocator, actively hurting throughput
   - Estimated speedup: **5--15%**

3. **Use model directly instead of pipeline** (optional, more work):
   - Use `AutoTokenizer` + `AutoModelForSequenceClassification` with `torch.inference_mode()`
   - Enable BF16/FP16 on the RTX 5070 Ti
   - Estimated additional speedup: **1.3--2x**

4. **Precompile aspect regexes** (minor):
   - Compile regex patterns once at module load, not per call
   - Or use Aho-Corasick/FlashText for multi-pattern matching
   - Estimated speedup: **10--30%** on CPU portion

**Combined estimate:** From ~30 minutes to **under 3--5 minutes** with batching + cache removal + BF16.

---

## Appendix: Case Study ASINs

| ASIN | Product | Total Reviews | Train | Val | Test |
|------|---------|--------------|-------|-----|------|
| B019BX7F86 | Huawei Nexus 6P (32GB Gold) | 2,062 | 2,061 | 1 | 0 |
| B07HD2X91Q | Nokia 7.1 (Android 9.0) | 341 | 339 | 1 | 1 |
| B0178GE72K | LG Nexus 5X (White 16GB) | 474 | 473 | 1 | 0 |
| B0178GE4FU | LG Nexus 5X (Black 16GB) | 209 | 207 | 2 | 0 |
| B00OL4DEMC | LG Tribute (Virgin Prepaid) | 247 | 247 | 0 | 0 |
