# Phase 2: Temporal Aggregation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build monthly multivariate time series per product from ABSA predictions, ready for LSTM-AE drift detection, PELT, and CUSUM in Phase 3.

**Architecture:** Filter PyABSA aspect-sentiment predictions to calendar months, apply shrinkage for sparse months, normalize with Median/MAD, build cell-level masks, and export to `data/timeseries/`. Star ratings aggregated separately as naive baseline. All logic lives in `src/data/aggregate.py`; the notebook orchestrates and validates.

**Tech Stack:** pandas, numpy, matplotlib, seaborn. No new dependencies.

---

## File Structure

| File | Role |
|------|------|
| `src/data/aggregate.py` | Core aggregation functions (replace stubs) |
| `notebooks/02_aggregation.ipynb` | Pipeline orchestration, QC, visualization, export |
| `data/timeseries/aspect_sentiment_monthly.parquet` | Primary output: long-format monthly aspect time series |
| `data/timeseries/star_rating_monthly.parquet` | Baseline: monthly star rating aggregates |
| `data/timeseries/aggregation_metadata.json` | Config snapshot (k, epsilon, min_months, etc.) |
| `docs/PHASE1_ABSA_GUIDE.md` | Minor update: reference Phase 2 outputs |
| `SENTINELDRIFT_PROJECT_DIRECTION.md` | Update Phase 2 status |

---

## Design Decisions (Multi-Model Consensus: Claude, GPT 5.4, Gemini 3.1 Pro)

| Decision | Value | Rationale |
|----------|-------|-----------|
| Window type | Calendar months (`freq='MS'`) | Aligns with real-world events |
| Shrinkage threshold | n < 3 mentions → shrink, n = 0 → masked | Prevents single-review noise |
| Shrinkage k | 5 | Standard empirical Bayes smoothing |
| Prior | Product-lifetime weighted mean (post-warm-up) | Stable anchor per product-aspect |
| Normalization | Median / MAD per product per aspect | Outlier-robust (anomalies don't suppress their own z-score) |
| MAD epsilon | 1e-6 | Prevents division by zero |
| Warm-up | First calendar month per product flagged | Launch/honeymoon volatility excluded from scoring |
| Missing months | Masked (NaN), no interpolation | Interpolation manufactures false smoothness |
| LSTM-AE features | 9 aspect scores + log(count+1) + verified_ratio = 11 | Consensus: start simple, add frequency as ablation |
| Min months for Phase 3 | 24 post-warm-up | Provides ~19 sliding windows of length 6 |
| Case studies | Keep 5 + add 1 control (significant_drift=False) | Need a stable product to prove no false alarms |

---

### Task 1: Replace `src/data/aggregate.py` stubs with working functions

**Files:**
- Modify: `src/data/aggregate.py` (full rewrite)

- [ ] **Step 1: Write the new aggregate.py module**

Replace the entire file with 5 functions: `build_monthly_aspect_grid`, `flag_warmup`, `apply_shrinkage`, `normalize_mad`, `build_star_rating_baseline`. All use vectorized pandas operations. Full code provided in implementation.

- [ ] **Step 2: Verify the module imports cleanly**

Run: `python -c "from src.data.aggregate import build_monthly_aspect_grid, apply_shrinkage, normalize_mad, build_star_rating_baseline, flag_warmup; print('OK')"`

Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add src/data/aggregate.py
git commit -m "Phase 2: implement temporal aggregation functions (shrinkage, MAD, grid builder)"
```

---

### Task 2: Build notebook Section 1-2 (Setup & Data Loading)

**Files:**
- Modify: `notebooks/02_aggregation.ipynb` (replace placeholder)

- [ ] **Step 1: Create notebook with setup and data loading cells**

Cell 0 (markdown): Title and Phase 2 contract overview
Cell 1 (code): Imports, paths, constants (k=5, EPSILON=1e-6, MIN_MONTHS=24, CANONICAL_ASPECTS)
Cell 2 (code): Load review_aspect_sentiment.parquet, filter to pyabsa_apc, load scaffold, load density data
Cell 3 (code): Schema assertions and summary statistics

- [ ] **Step 2: Validate notebook JSON**

Run: `python -c "import json; json.load(open('notebooks/02_aggregation.ipynb')); print('valid')"`

---

### Task 3: Build notebook Section 3-5 (Aggregation, Shrinkage, Normalization)

**Files:**
- Modify: `notebooks/02_aggregation.ipynb`

- [ ] **Step 1: Add aggregation cells**

Cell 4 (markdown): Section 3 header — Raw Monthly Aggregation
Cell 5 (code): Call `build_monthly_aspect_grid()`, print grid shape and summary
Cell 6 (markdown): Section 4 header — Shrinkage & Warm-up
Cell 7 (code): Call `flag_warmup()` then `apply_shrinkage(k=5)`, print stats on shrunk vs raw vs masked
Cell 8 (markdown): Section 5 header — Median/MAD Normalization
Cell 9 (code): Call `normalize_mad(epsilon=1e-6)`, print zero-MAD report and normalized score distribution

- [ ] **Step 2: Validate notebook JSON**

---

### Task 4: Build notebook Section 6-7 (Masks, Star Ratings, Case Studies)

**Files:**
- Modify: `notebooks/02_aggregation.ipynb`

- [ ] **Step 1: Add mask, baseline, and case study cells**

Cell 10 (markdown): Section 6 header — Star Rating Baseline
Cell 11 (code): Call `build_star_rating_baseline()`, print summary
Cell 12 (markdown): Section 7 header — Case Study Audit & Control Selection
Cell 13 (code): Load case study ASINs, check density criteria (24+ months, 5+ aspects), find 1 control ASIN (significant_drift=False, density-matched), display comparison table

- [ ] **Step 2: Validate notebook JSON**

---

### Task 5: Build notebook Section 8-9 (QC Validation & Export)

**Files:**
- Modify: `notebooks/02_aggregation.ipynb`

- [ ] **Step 1: Add QC and export cells**

Cell 14 (markdown): Section 8 header — Validation & Quality Checks
Cell 15 (code): QC checks — coverage heatmap (products × months), aspect availability per product, shrinkage scatter plot (raw vs shrunk colored by mention_count), zero-MAD products report
Cell 16 (code): Case study timeline plots — 3 subplots per case study showing raw → shrunk → normalized aspect sentiment over time
Cell 17 (markdown): Section 9 header — Export
Cell 18 (code): Export to data/timeseries/ — aspect_sentiment_monthly.parquet, star_rating_monthly.parquet, aggregation_metadata.json. Print file sizes and shapes.
Cell 19 (code): Phase 3 preview — show one example of building a sliding window tensor [T, 11] for one product
Cell 20 (markdown): Phase 2 Summary

- [ ] **Step 2: Validate notebook JSON**

---

### Task 6: Update documentation

**Files:**
- Modify: `SENTINELDRIFT_PROJECT_DIRECTION.md`
- Modify: `docs/NEXT_STEPS_PHASE2_ONWARDS.md`

- [ ] **Step 1: Update project direction Phase 2 status**

Mark Phase 2 tasks as completed with the actual design decisions.

- [ ] **Step 2: Update NEXT_STEPS with Phase 2 completion notes**

Add completion checkmarks to Priority 3 section.

- [ ] **Step 3: Update memory**

Save Phase 2 completion details to memory for future sessions.

- [ ] **Step 4: Commit all changes**

```bash
git add notebooks/02_aggregation.ipynb data/timeseries/ SENTINELDRIFT_PROJECT_DIRECTION.md docs/NEXT_STEPS_PHASE2_ONWARDS.md
git commit -m "Phase 2 temporal aggregation: monthly aspect series, shrinkage, MAD normalization"
```

---

### Task 7: Final 3-model review

- [ ] **Step 1: Consult GPT and Gemini for code review of notebook and source module**
- [ ] **Step 2: Address any issues found**
- [ ] **Step 3: Final commit and push**

---

## Verification Checklist

- [ ] `src/data/aggregate.py` imports without errors
- [ ] Notebook runs end-to-end without errors
- [ ] `data/timeseries/aspect_sentiment_monthly.parquet` exists with correct schema
- [ ] `data/timeseries/star_rating_monthly.parquet` exists
- [ ] Shrinkage scatter plot shows expected funnel pattern
- [ ] Coverage heatmap shows no unexpected gaps
- [ ] Case study timelines look reasonable
- [ ] Zero-MAD products identified and handled
- [ ] Warm-up months flagged correctly (first month per product)
- [ ] No NaN in norm_score where aspect_mask is True (except warm-up)
- [ ] Star rating baseline has same product-month index
- [ ] 1 control ASIN selected and validated
- [ ] All docs updated
- [ ] JSON valid for notebook
