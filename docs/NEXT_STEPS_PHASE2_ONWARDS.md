# SentinelDrift: Next Steps (Phase 2 Onwards)

> Multi-model consensus: Claude Opus 4.6, GPT 5.4, Gemini 3.1 Pro (3 rounds of iteration)
> Date: 3 April 2026 | Deadline: 20 April 2026 (17 days)

---

## Resolved Disagreements

These points were debated across 3 rounds. The final resolutions are:

| Question | Resolution | Reasoning |
|----------|-----------|-----------|
| Missing months: interpolate? | **NO interpolation for detection.** Interpolation only for visualization (mark clearly). Use shrinkage for sparse months. | Interpolation manufactures artificial smoothness that defeats anomaly detection. |
| Case study ASINs: abandon or audit? | **Hybrid: audit with rubric, then pick for narrative.** Filter for >1,500 reviews + monthly density. From eligible pool, pick 2 controversy + 1 control. | Pure data selection leads to boring results; pure narrative leads to sparse data. |
| LSTM-AE: primary or conditional? | **Conditional.** Classical baselines (PELT/CUSUM) are the guaranteed result. If LSTM-AE underperforms, position it as exploratory. Let empirical results dictate. | Data may be too sparse per product for the LSTM-AE to shine. Honest comparison is what markers want. |
| Calendar months vs 30-day windows? | **Calendar months.** | Align with real-world events (holidays, firmware rollouts). Easier to explain and plot. |
| Dashboard? | **Kill it.** Static matplotlib/seaborn figures only. Optional tiny Streamlit in final 1-2 days if everything else is done. | 3-4 days of CSS/layout debugging is not worth it with 17 days left. |
| Honeymoon phase? | **Exclude first calendar month per product** from drift scoring and threshold tuning. Keep in descriptive plots. | Launch periods have volatile reviews (early adopters, hype) that are not representative of drift. |

---

## What to Kill (Do Not Spend Time On)

- "Fingerprint" as 10th aspect
- ATEPC architecture (Dilara's approach)
- Captum IntegratedGradients for explainability
- Interactive dashboard (Streamlit/Dash/React)
- Expanding gold labels from 217 to 400+
- Per-product LSTM-AEs
- Large hyperparameter sweeps

---

## Priority 1: ABSA Stabilization -- COMPLETED (3 April 2026)

- [x] **Eval protocol fixed:** Both models evaluated on same 43 test-split triplets
- [x] **Gold labels annotated:** 216 rows human-corrected, 13 marked `aspect_valid=False`
- [x] **Sentence-level context:** NLTK `sent_tokenize` ±1 sentence, fixes DeBERTa truncation
- [x] **Metrics finalized:** DL CV Macro F1 = **0.883** [0.826, 0.934], LR CV = 0.275. McNemar p < 0.001. (5-fold StratifiedGroupKFold, n=203)
- [x] **ABSA pipeline FROZEN:** PyABSA APC is the canonical downstream model
- [x] **Review scaffold exported:** `review_scaffold.parquet` (146,669 dense reviews) for Phase 2 coverage

---

## Priority 2: Case Study Selection (Days 3-4)

### Audit Rubric

A product is eligible for case study if ALL of these are true:

| Criterion | Threshold |
|-----------|-----------|
| Total reviews | >= 1,500 |
| Active months with >= 3 reviews | >= 12 |
| Max gap between active months | <= 6 months |
| Aspect coverage | >= 5 of 9 canonical aspects detected |

### Selection Strategy

From the eligible pool, select:

1. **Primary case (controversy):** A phone with a documented real-world failure (battery scandal, bootloop, botched update). This is your hero story.
2. **Control case (clean):** A phone with no known issues. Proves the system doesn't false-alarm on stable products.
3. **Backup case (secondary controversy):** In case the primary is inconclusive.

**Note:** If any of the current 5 ASINs pass the rubric, keep them. The Nexus 6P bootloop is well-documented and makes an excellent primary case IF it has enough monthly density.

---

## Priority 3: Phase 2 -- Temporal Aggregation (Days 4-7)

### Aggregation Pipeline

```
For each product:
  For each calendar month:
    For each of 9 canonical aspects:
      1. Collect all aspect-sentiment predictions in that month
      2. If n >= 3: compute raw mean sentiment
      3. If n < 3: apply shrinkage toward product-lifetime aspect mean
      4. Record: mean_sentiment, review_count, aspect_mention_count
```

### Shrinkage Formula (for sparse months)

```
x_shrunk = (n / (n + k)) * x_window + (k / (n + k)) * x_product
```

Where:
- `n` = number of reviews mentioning this aspect in this month
- `k` = 5 (smoothing parameter)
- `x_window` = raw mean sentiment for this month
- `x_product` = lifetime mean sentiment for this product-aspect pair

**Rationale:** Pulls noisy single-review months toward the product baseline. A month with 1 angry review doesn't crash the whole time series.

### Normalization

Use **Median / MAD (Median Absolute Deviation)** per product, per aspect. NOT z-score (mean/std).

**Why:** Anomalies pull the mean and inflate the standard deviation, which suppresses the z-score of the anomaly itself. Median/MAD is robust to outliers.

```python
median = series.median()
mad = (series - median).abs().median() * 1.4826  # scale factor for normal
normalized = (series - median) / mad
```

### Missing Months

- **For detection models:** Do NOT interpolate. Use masking (LSTM-AE) or require contiguous data (PELT/CUSUM).
- **For visualization only:** Linear interpolation is acceptable but must be marked clearly on plots.

### Warm-Up Handling

Exclude the **first observed calendar month** per product from drift scoring and threshold tuning. Keep it in descriptive plots. Launch periods have volatile reviews that don't represent drift.

### Output

Per product: a matrix of shape `[n_months, 9_aspects]` plus metadata columns (review_count, month_label).
Save to `data/timeseries/`.

---

## Priority 4: Phase 3 -- Drift Detection (Days 8-12)

### Statistical Baselines (Days 8-9)

#### PELT (Ruptures Library)
- Run per-aspect on the calendar-month time series
- Use `CostRank` (nonparametric) -- sentiment is bounded and multimodal
- Tune penalty on validation/synthetic data, not per case study
- Merge detections within +/-1 month into a single "event"

#### CUSUM
- Two-sided on normalized series
- Starting point: `k = 0.5` SD, grid search for `h`
- Good for detecting gradual drift (e.g., slow battery degradation over months)

### LSTM-Autoencoder (Days 10-12)

#### Architecture

```
Input (9 aspects + count features)
  -> LSTM Encoder (1 layer, hidden=16-32, dropout=0.1)
  -> Latent bottleneck (8-16 dims)
  -> LSTM Decoder (1 layer, hidden=16-32)
  -> Output (9 aspects)
```

- **Sequence length:** 6 calendar months
- **Loss:** Masked MSE (ignore months with zero reviews even after shrinkage)
- **Optimizer:** Adam, lr=1e-3, early stopping, gradient clipping
- **Seeds:** Run with 3 random seeds for stability

#### Training Regime

- Train ONE global model across all products (not per-product)
- **Split by product** (not by sliding window) to avoid leakage
  - Train: 70% of products
  - Val: 15% of products
  - Test: 15% of products
- Products must have >= 12 valid months to be included
- Use `torch.inference_mode()` for evaluation

#### Anomaly Scoring

- Score each window by reconstruction error (MSE of last step in sequence)
- Optional: 3-window moving average smoothing
- Threshold: fit to training error distribution (e.g., 95th percentile)

#### Go/No-Go Decision

After training, compare LSTM-AE performance vs PELT/CUSUM:
- If LSTM-AE outperforms: it becomes the primary result
- If LSTM-AE underperforms: promote classical methods to main result, position LSTM-AE as exploratory
- **Either outcome is academically valid** -- honest comparison is what markers reward

---

## Priority 5: Evaluation Framework (Days 13-15)

### Semi-Synthetic Benchmark

Take clean product timelines and inject known shifts at the **review-label level** (not aggregated series):

| Drift Type | Method | Purpose |
|-----------|--------|---------|
| Step drop | Flip 30% of one aspect's sentiments from positive to negative in month X | Sudden hardware failure |
| Gradual drift | Flip 10% in month X, 20% in X+1, 30% in X+2 | Slow degradation |
| Transient shock | Flip 30% in month X only, revert in X+1 | One-off event (bad batch) |
| Multi-aspect shift | Step drop on 2-3 aspects simultaneously | Systemic quality issue |

Then recompute monthly aggregates and run through all three detectors.

### Metrics

| Metric | Description |
|--------|-------------|
| Event-level Precision | Of detected events, how many are real? (+/-1 month tolerance) |
| Event-level Recall | Of real events, how many were detected? |
| Event-level F1 | Harmonic mean of above |
| Mean Detection Delay | How many months late was the alarm? |
| False Alarms per Product-Year | How often does the system cry wolf? |

### Real Case Studies

- Primary case: show the detected drift aligns with the documented real-world event
- Control case: show no false alarms on a stable product
- Backup case: secondary validation

---

## Priority 6: Attribution / Explainability (Days 14-15)

### Aspect Delta Ranking (Simple, 10 lines of code)

When an anomaly is flagged at month X:

```python
pre_window = df[(month >= X-3) & (month < X)]
post_window = df[(month >= X) & (month < X+3)]
delta = post_window.mean() - pre_window.mean()
# Rank aspects by absolute delta
```

The aspect with the largest negative delta is the explanation.

### For LSTM-AE: Per-Dimension Reconstruction Error

If the LSTM-AE flags an anomaly, check which aspect dimension had the highest reconstruction error. Compare this with the aspect delta ranking -- do they agree?

If they disagree, that's interesting (discuss in report), not a failure.

### Supporting Evidence

Pull 5-10 sample reviews from the drift window as qualitative evidence. A quote like "battery dies after 2 hours now" makes the detection actionable.

---

## Priority 7: Presentation / Figures (Days 16-17)

### Core Figures (matplotlib/seaborn)

1. **Timeline plot:** Aspect sentiment over time with vertical lines at detected change points
2. **Method comparison:** LSTM-AE vs PELT vs CUSUM detections overlaid on same timeline
3. **Aspect delta bar chart:** Which aspects drove each detected drift
4. **Semi-synthetic results table:** Precision/Recall/F1/Delay for each method x drift type
5. **ABSA model comparison:** PyABSA APC vs TF-IDF+LR per-aspect F1

### Presentation Narrative

"Products drift. Star ratings are too coarse to tell you why. We built a system that extracts aspect-level sentiment, aggregates it over time, and detects drift using both statistical and deep-learning methods. Here is how they compare."

- Every chart slide: one-sentence takeaway in the title
- End with 3-4 specific deployment recommendations for IntelliSys

---

## Suggested Team Split

| Member | Focus | Days |
|--------|-------|------|
| Member 1 | Gold label annotation, fix eval mismatch, ABSA freeze | 1-3 |
| Member 2 | Case study audit, Phase 2 aggregation pipeline | 3-7 |
| Member 3 | PELT + CUSUM implementation | 8-9 |
| Member 4 | LSTM-AE implementation | 10-12 |
| All | Semi-synthetic evaluation, figures, writing | 13-17 |

---

## Suggested Schedule

| Days | Date Range | Focus |
|------|-----------|-------|
| 1-2 | Apr 3-4 | Annotate 217 labels, fix eval mismatch, freeze ABSA |
| 3-4 | Apr 5-6 | Audit case studies, select primary/control/backup |
| 4-7 | Apr 6-9 | Phase 2 aggregation: calendar months, shrinkage, MAD normalization |
| 8-9 | Apr 10-11 | PELT + CUSUM on case study timelines |
| 10-12 | Apr 12-14 | Global LSTM-AE: build, train, compare vs baselines |
| 13-15 | Apr 15-17 | Semi-synthetic injection, evaluation metrics, attribution |
| 16-17 | Apr 18-19 | Figures, writing, presentation prep |
| Buffer | Apr 20 | Final cleanup, submission |

---

## If Time Slips: What to Cut (in order)

1. Optional Streamlit dashboard
2. 30-day window robustness check (appendix)
3. `months_since_launch` feature
4. Transient shock + multi-aspect synthetic injection types (keep step drop + gradual)
5. LSTM-AE (promote PELT/CUSUM to main result, acknowledge LSTM-AE as deferred)

**Do NOT cut:** warm-up handling, label-level injection, hybrid case-study rule, evaluation metrics.
