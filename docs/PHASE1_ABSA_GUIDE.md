# Phase 1: Aspect-Based Sentiment Analysis (ABSA) -- Team Guide

> Last updated: 8 April 2026
> Author: Alex (M1 Data Lead)
> Reviewed by: Claude Opus 4.6, GPT 5.4, Gemini 3.1 Pro

---

## 1. Overview

Phase 1 extracts **per-aspect sentiment** from smartphone review text. Every review is scanned for mentions of 9 canonical aspects (battery, camera, display, etc.), and each mention is classified as positive, negative, or neutral. These aspect-sentiment scores become the multivariate input for Phase 2 (temporal aggregation) and Phase 3 (drift detection with LSTM-AE, PELT, CUSUM).

Two models are compared:

| Model | Type | Macro F1 | Notes |
|-------|------|----------|-------|
| **PyABSA APC** (DL) | FAST-LSA-T-V2 on DeBERTa-v3-base | **0.883** | Zero-shot, sentence-level context, CUDA batched |
| **TF-IDF + Logistic Regression** (ML) | Word+char n-grams, one-hot aspect | 0.275 | 4-class (none/pos/neg/neu), class_weight=balanced |

**Status (8 April 2026):** Primary evaluation uses **5-fold StratifiedGroupKFold CV** on all 203 valid gold triplets (126 reviews), grouped by review_pk. DL Macro F1 = **0.883** [0.826, 0.934], LR Macro F1 = 0.275 [0.219, 0.332]. McNemar p < 0.001 (models significantly different). DL significantly outperforms ML baseline. Temporal holdout (n=43) retained in notebook Appendix A as secondary check.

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

### DL: PyABSA APC (FAST-LSA-T-V2)

- **Model:** FAST-LSA-T-V2 on DeBERTa-v3-base (PyABSA 2.4.2 `english` checkpoint)
- **Strategy:** For each detected aspect, extract **sentence-level context** (±1 neighbor sentence via NLTK `sent_tokenize`), inject `[B-ASP]...[E-ASP]` tags, classify aspect polarity. Fixes silent truncation of long reviews at DeBERTa's 512-token limit.
- **Runs on GPU:** Yes (CUDA device 0, `torch.inference_mode()`, batched predict)
- **Output:** 3-class probabilities (`p_neg`, `p_neu`, `p_pos`) + `sentiment_score = p_pos - p_neg`
- **Fallback:** HuggingFace `cardiffnlp/twitter-roberta-base-sentiment-latest` (BF16) if PyABSA fails
- **Source:** `src/absa/pyabsa_runner.py`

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

> **Important:** ABSA evaluation uses reviews from all 84 dense products (val+test splits), NOT from the 5 case study ASINs. The case study ASINs have near-zero val/test reviews due to the temporal split. See **Appendix B** for a full explanation of why this is the case and what it means.

### What was done

- 216 gold labels human-reviewed (3 April 2026), 13 marked `aspect_valid=False`, 203 valid
- **Primary evaluation (April 8 update):** Stratified Grouped 5-fold CV on all 203 valid gold triplets
  - Grouped by `review_pk` (prevents leakage from multi-aspect reviews)
  - Stratified by aspect+sentiment combination
  - Both models evaluated on exact same test instances per fold
  - Review-grouped bootstrap CIs (n=2000) and McNemar's test for significance
- **Secondary evaluation:** Temporal holdout (train TF-IDF on val/2022, test both on 2023, n=43) -- retained as robustness check

### Primary results: 5-fold cross-validated (n=203)

| Metric | DL (PyABSA APC) | ML (TF-IDF+LR) |
|--------|-----------------|-----------------|
| CV Macro F1 | **0.883** [0.826, 0.934] | 0.275 [0.219, 0.332] |
| CV Weighted F1 | **0.906** [0.860, 0.949] | 0.368 [0.298, 0.442] |
| McNemar p-value | < 0.001 (significant) | -- |
| Eval set | 203 gold triplets (126 reviews) | 203 (same) |

> 5-fold `StratifiedGroupKFold` with review-grouped bootstrap CIs (n=2000). No review appears in both train and test within the same fold.

### Secondary results: temporal holdout (n=43, underpowered)

| Metric | DL (PyABSA APC) | ML (TF-IDF+LR) |
|--------|-----------------|-----------------|
| Macro F1 | **0.927** | 0.314 |
| Spearman rho | 0.478 (p=0.008) | -- |
| Eval set | 43 test-split triplets | 43 (same) |

> **Caveat:** The temporal holdout has only 43 test triplets. Five aspects have fewer than 5 samples (camera=1, connectivity=1). A single misclassification swings Macro F1 by ~11%. This result is directionally valid but should not be the primary reported metric.

### Why we switched from temporal holdout to k-fold CV (multi-model consensus)

**Problem:** The temporal split (val=2022, test=2023) of gold labels created an extremely sparse test set. Camera and connectivity had 1 sample each, making per-aspect F1 meaningless for those aspects.

**Solution:** StratifiedGroupKFold CV on all 203 gold triplets. This is methodologically correct because:
- ABSA is a text classification task, not a time-series task -- temporal ordering serves no purpose
- PyABSA is zero-shot (never trained on our data) -- the split does not affect its predictions
- TF-IDF+LR trains on each fold's training portion independently
- The temporal split matters only for the LSTM-AE drift detector (Phase 3), which operates on aggregated monthly time series, not individual reviews

**Consensus:** Claude Opus 4.6, GPT 5.4, and Gemini 3.1 Pro all independently recommended this design (April 8 2026).

---

## 6. Results & Output Files

| File | Location | Description |
|------|----------|-------------|
| DL predictions | `results/absa/dl_predictions.csv` | Long-format: one row per (review, aspect) with sentiment |
| LR predictions | `results/absa/lr_predictions.csv` | Same format for TF-IDF+LR |
| Metrics | `results/absa/metrics.json` | Per-aspect F1, macro F1, Spearman for both models |
| Confusion matrices (temporal) | `results/absa/dl_confusion_matrix.png`, `lr_confusion_matrix.png` | Secondary (n=43) |
| Confusion matrices (CV) | `results/absa/cv_confusion_matrices.png` | Primary (n=203) |
| Model comparison (temporal) | `results/absa/model_comparison.png` | Side-by-side bar chart (n=43) |
| Model comparison (CV) | `results/absa/cv_model_comparison.png` | Side-by-side bar chart (n=203) |
| Case study coverage | `results/absa/case_study_coverage.png` | Temporal coverage of 5 ASINs |
| Gold label dist | `results/absa/gold_label_distribution.png` | Label balance |
| TF-IDF+LR model | `models/absa/tfidf_lr/` | clf.joblib, tfidf_word.joblib, tfidf_char.joblib, config.json |
| PyABSA checkpoints | `checkpoints/` | FAST-LSA-T-V2 APC + FAST-LCF-ATEPC (Git LFS) |

---

## 7. Label Status -- HUMAN ANNOTATION COMPLETE

- **216 rows** reviewed by project lead (3 April 2026)
- **13 rows** marked `aspect_valid=False` (false-positive aspect detections: wrong context, previous phone, keyword misfire)
- **203 valid rows** used for evaluation
- Evaluation uses **test split only**: 44 raw test rows, **43 evaluated** after aspect_valid filtering
- All rows have `human_corrected=True`, `source_model`, `generation_timestamp`, and `aspect_valid` columns
- Proxy-label evaluation is **obsolete** -- all reported metrics are on human-corrected labels

**Remaining limitations:**
- Single annotator (no inter-annotator agreement computed due to deadline)
- Test support is thin for some aspects: camera (1), connectivity (0 after filtering), build (2), software (2)
- Aspect detection recall not formally measured (classification F1 is 0.883 CV, but missed aspects are not counted)

Detailed annotation process and column definitions are in `docs/ABSA_GOLD_LABELLING_GUIDE.md`.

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

This is safe because DeBERTa is encoder-only (`is_decoder` is always `False`). **Tested and working** as of 3 April 2026 -- PyABSA APC loads and runs on CUDA with this patch applied.

### Multi-Model Review Findings (Claude + GPT 5.4 + Gemini 3.1 Pro)

The following issues were identified during collaborative review:

1. **Evaluation protocol mismatch** (GPT): DL metrics were computed on all 217 proxy triplets, while LR used a different 61-example test split. **Fixed:** both models now evaluated on same 44 test-split triplets.
2. **Aspect window too small** (Gemini): The 80-character window around aspect keywords may miss sentiment words. **Fixed:** replaced with sentence-level context extraction (±1 neighbor sentence via NLTK `sent_tokenize`). Also prevents silent truncation of [B-ASP] tags on long reviews.
3. **TF-IDF baseline can't do true ABSA** (Gemini): Whole-review TF-IDF + one-hot aspect can't link specific sentiment words to specific aspects. This is an architectural limitation, not a tuning problem.
4. **Combined export double-count risk** (GPT): If Phase 2 doesn't filter by `source_model`, every review-aspect pair will be counted twice (once for DL, once for LR).
5. **Score semantics differ** (GPT): DL `sentiment_score` is `p_pos - p_neg` (continuous), LR `sentiment_score` is ordinal {-1, 0, 1}. Phase 2 must not mix them.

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
| keyword | str | `battery life` | The synonym that was matched (empty for TF-IDF) |
| sentiment_label | str | `positive` | positive/negative/neutral |
| sentiment_score | float | 0.72 | `p_pos - p_neg` (DL) or ordinal {-1,0,1} (LR) |
| confidence | float | 0.92 | Model confidence |
| p_neg | float | 0.08 | Negative class probability |
| p_neu | float | 0.20 | Neutral class probability |
| p_pos | float | 0.72 | Positive class probability |
| source_model | str | `pyabsa_apc` | `pyabsa_apc`, `pyabsa_apc_error`, `hf_sentiment_fallback`, or `tfidf_lr` |

**Note:** For TF-IDF rows, `p_neg + p_neu + p_pos < 1` because the 4-class model includes "none" which absorbs the remainder.

**Phase 2 must:**
- Filter by `source_model` (pick ONE model, don't mix)
- Average sentiment per review per aspect BEFORE averaging per window (avoid one verbose reviewer dominating)
- Handle missing aspects (impute or forward-fill)

---

## 11. Known Limitations

1. **Single annotator** -- labels corrected by one reviewer; inter-annotator agreement not computed
2. **PyABSA is zero-shot** -- trained on restaurant/laptop data, not smartphones; yet achieves 0.883 CV Macro F1
3. **Aspect detection recall unmeasured** -- classification accuracy is high but missed aspects are a blind spot
4. **Noisy synonyms** -- generic words like "fast", "slow", "app", "design" may trigger false positives
5. **First mention only** -- if a review mentions "battery" three times with different sentiments, only the first is kept
6. **Neutral class is weak** -- 22% recall, partly due to proxy label definition
7. **Small gold set** -- 130 reviews, some aspects have <10 samples (build=6)
8. **Not true ABSA for TF-IDF** -- the baseline can't link sentiment to specific aspects (architectural limitation)

---

## 12. GPU Optimization Notes

### Current state (as of 3 April 2026)

**Implemented:**
- `torch.inference_mode()` wrapping all inference (no autograd overhead)
- `gc.collect()` and `torch.cuda.empty_cache()` removed from inner loop (these hurt throughput)
- Two-phase inference: aspect detection (CPU) then sentiment classification (GPU)
- PyABSA warning suppression during batch inference (prevents 194K log lines)
- HuggingFace fallback uses BF16 (`torch.bfloat16`) on RTX 5070 Ti
- Aspect window increased from 80 to 200 chars
- Error rows tagged as `pyabsa_apc_error` for Phase 2 filtering

**PyABSA path:** Processes per-item (DeBERTa relative position encoding prevents true batching under transformers 5.x). Expected runtime: **~1--2 hours** for 146K reviews (~194K aspect pairs).

**HuggingFace fallback path:** True batched inference with `batch_size=64`. Expected runtime: **~30 minutes** for the same corpus.

### Deferred optimizations

1. **Precompile aspect regexes** -- compile once at module load, not per call. Or use Aho-Corasick/FlashText.
2. **Sentence-level aspect detection** -- Dilara's approach (see BRANCH_COMPARISON_ABSA.md), narrows context window.
3. **If OOM observed:** add periodic `torch.cuda.empty_cache()` every ~2000 pairs (GPT recommended against adding preemptively).

---

## Appendix A: Case Study ASINs

| ASIN | Product | Total Reviews | Train | Val | Test |
|------|---------|--------------|-------|-----|------|
| B019BX7F86 | Huawei Nexus 6P (32GB Gold) | 2,062 | 2,061 | 1 | 0 |
| B07HD2X91Q | Nokia 7.1 (Android 9.0) | 341 | 339 | 1 | 1 |
| B0178GE72K | LG Nexus 5X (White 16GB) | 474 | 473 | 1 | 0 |
| B0178GE4FU | LG Nexus 5X (Black 16GB) | 209 | 207 | 2 | 0 |
| B00OL4DEMC | LG Tribute (Virgin Prepaid) | 247 | 247 | 0 | 0 |

---

## Appendix B: Why Case Study ASINs Have No Eval Data (READ THIS)

### The short version

Our case study products (Nexus 6P, Nokia 7.1, Nexus 5X, LG Tribute) have **almost zero reviews in the val and test splits**. This is expected behaviour, not a bug. Here is why, and what it means for our work.

### How the data is split

The Amazon Reviews 2023 dataset (Hou et al., 2024) uses a **temporal (chronological) split**, not a random one:

| Split | Date Range | Reviews | % of Dataset |
|-------|-----------|---------|-------------|
| **train** | Oct 2003 -- Dec 2021 | 298,269 | 95.6% |
| **val** | Jan 2022 -- Dec 2022 | 10,242 | 3.3% |
| **test** | Jan 2023 -- Sep 2023 | 3,589 | 1.1% |

This means every review is assigned to a split based on **when it was posted**, not at random. A review from 2019 is always in train. A review from 2023 is always in test.

### Why our case study products are empty in val/test

Our 5 case study ASINs are **older or discontinued phones**:

- **Nexus 6P** -- released 2015, discontinued ~2017. Famous for bootloop-of-death and battery failures.
- **LG Nexus 5X** -- released 2015, discontinued ~2017. Same bootloop issues.
- **Nokia 7.1** -- released 2018, discontinued ~2020.
- **LG Tribute** -- budget phone, released 2014, discontinued long before 2022.

Nobody reviews these phones in 2022-2023. Their entire review history falls in the **train** period (pre-2022). That is why they have 0-2 val/test reviews.

### Is this a problem?

**For ABSA evaluation: yes, partially.** We cannot evaluate our sentiment model on the exact products we later analyse for drift. The notebook handles this by evaluating on all 84 dense products that DO have val/test reviews (11,348 reviews total, ~200 sampled for gold labelling). This is a valid workaround but means we are testing the model on newer phones (2022-2023 language) and applying it to older phones (2015-2018 language).

**For drift detection (Phase 3): no, this is fine.** Drift detection uses the full chronological time series of each product. The LSTM-AE, PELT, and CUSUM algorithms work on the temporal sequence of aspect sentiments -- they don't need a val/test split in the same way. The case study ASINs were chosen *because* they have known real-world hardware failures (bootloops, battery degradation) that make them ideal for validating drift detection.

### What the team should know

1. **Don't panic** when you see 0 val/test reviews for case study ASINs -- this is expected
2. **The ABSA evaluation metrics** (Section 5) are computed on the 84 dense products, NOT on the case study ASINs. This is stated in the notebook output.
3. **There is a domain gap** between what we evaluate on (2022-2023 phones like iPhones, Galaxys) and what we deeply analyse for drift (2015-2018 phones like Nexus 6P). The vocabulary may differ (e.g., "5G" and "refresh rate" vs "bootloop" and "headphone jack").
4. **We should acknowledge this in the write-up** -- markers reward honest methodology reflection. Frame it as: "ABSA was validated on held-out temporal data; drift case studies use older products where direct held-out evaluation was not possible due to the temporal split."
5. **Recommended mitigation:** A small manual spot-check (~20 reviews from the case study ASINs' historical period) to verify the ABSA model produces sensible results on older phone language. This is NOT a formal evaluation, just a sanity check.

### Why we kept these case study ASINs anyway

Switching to newer phones (e.g., iPhone 13, Galaxy S21) would fix the eval gap but **destroy the drift narrative**. Those phones haven't been out long enough to experience the kind of dramatic sentiment shifts that make our project interesting. The Nexus 6P bootloop is one of the most well-documented product failures in smartphone history -- it's the perfect ground truth for demonstrating drift detection.

**Bottom line:** The case study selection prioritises *drift detection validity* over *ABSA evaluation convenience*, which is the right trade-off for this project.

### Multi-model consensus (3 April 2026)

This issue was reviewed by Claude Opus 4.6, GPT 5.4, and Gemini 3.1 Pro:

- **All three agreed** the case study ASINs should not be changed
- **All three agreed** the disconnect should be acknowledged in the write-up
- **All three agreed** a small manual audit on case study ASIN reviews is recommended
- **Disagreement:** Gemini argued the temporal split should be abandoned entirely for ABSA eval (use random split instead). GPT and Claude argued the temporal split is defensible if the disconnect is acknowledged and a manual audit is added. **Decision: keep the temporal split** (less risky given the April 20 deadline, and the temporal split is methodologically correct for a drift project)
