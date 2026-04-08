# SentinelDrift -- Project Direction

> WM9B7 AI & Deep Learning | IntelliSys Ltd. | Due: WC 20 April 2026
> Last updated: 3 April 2026

---

## The Problem

Mobile phone manufacturers discover product quality issues too late -- after return spikes or social media blowups. SentinelDrift detects **when** product sentiment shifts, **which aspects** (battery, camera, screen, software) drive it, and surfaces this through an interactive dashboard.

**The core question:** Does a deep-learning drift detector (LSTM-Autoencoder) outperform classical statistical methods (PELT, CUSUM) at detecting sentiment shifts in review time series?

---

## Data Pipeline Contract

All downstream work consumes these files. Regenerate by rerunning `00_eda.ipynb`.

| File | Path | Content |
|------|------|---------|
| Clean reviews | `data/processed/smartphone_reviews_clean.parquet` | 312,100 rows, 16 cols. Canonical dataset. |
| Clean reviews | `data/processed/cellphone_reviews_clean.csv.gz` | Same data, compressed CSV. |
| Product density | `data/processed/product_density.csv` | 1,501 products with review density metrics + qualifying_months. |
| Drift scores | `data/processed/drift_scores.csv` | 331 dense products with BH-FDR corrected drift statistics. |
| Case study ASINs | `data/processed/case_study_asins.txt` | 5 products selected for deep analysis. |

**Schema:** `user_id`, `review_text`, `review_title`, `review_text_combined`, `rating`, `timestamp`, `parent_asin`, `verified_purchase`, `helpful_vote`, `product_title`, `split`, `store`, `categories`, `features`, `description`, `is_surge_day`

**Cleaning applied:** Title keyword filtering (accessories removed), HTML decoding + URL removal, review_text_combined (title + body concatenation), null/empty/short text removed (<5 tokens on combined text), deduplication on (user_id, parent_asin, review_text, timestamp), non-English removed, helpful_vote clamped to >=0, product-adaptive surge detection (flagged, not removed).

**Density filter (analysis only, NOT applied to export):** 12+ active months, avg 5+ reviews/month, max gap <= 6 months (computed on analysis-grade months with >=3 reviews). 331 products pass. Full 1,501-product dataset exported for all downstream use.

---

## Scope

This document covers the sentiment-drift pipeline. RAG and dashboard implementation choices are handled separately.

| Component | Role |
|-----------|------|
| **PyABSA** (FAST-LSA-T-V2 APC) | Extract aspect-level sentiment from review text |
| **TF-IDF + Logistic Regression** | ML baseline for ABSA comparison |
| **LSTM-Autoencoder** | Primary DL drift detector -- the architecture we showcase |
| **PELT** (ruptures, CostRank) | Statistical baseline for drift detection (offline, optimal) |
| **CUSUM** | Statistical baseline for drift detection (sequential, online) |
| **Captum IntegratedGradients** | Token-level explainability on PyABSA |
| **Aspect delta ranking** | Post-hoc explanation of detected drift events |

---

## Pipeline

```
Phase 0: EDA & Cleaning .............. DONE  (00_eda.ipynb)
Phase 1: ABSA ........................ DONE  (01_absa.ipynb)
Phase 2: Temporal Aggregation ........ DONE  (02_aggregation.ipynb)
Phase 3: Drift Detection ............. NEXT  (03_drift_detection.ipynb)
Phase 4: Attribution ................. TODO  (04_explainability.ipynb)
Phase 5: Dashboard + Presentation .... TODO
```

---

### Phase 0: EDA & Cleaning -- DONE

Go/no-go gate passed: 102 of 331 dense products show statistically significant drift (BH-FDR corrected monthly Mann-Whitney U, rolling delta >= 0.5, |Cohen's d| >= 0.5).

Output: Clean dataset (312,100 rows, 16 cols) + density metrics + drift scores + 5 case study ASINs.

---

### Phase 1: ABSA

**Goal:** Extract per-aspect sentiment from review text. Compare DL (PyABSA) vs ML (TF-IDF+LR). These aspect scores become the multivariate input for all Phase 3 drift detectors.

**Tasks:**
- [x] Verify temporal coverage of case study ASINs across train/val/test splits before any modelling
- [x] Run PyABSA zero-shot on ~100 sample reviews, inspect outputs manually
- [x] Label review-aspect-sentiment triplets for evaluation -- 216 pseudo-labels generated, 216/216 human-corrected (13 marked aspect_valid=False)
- [x] Evaluate per-aspect F1: PyABSA APC CV Macro F1 = **0.883** [0.826, 0.934] on 203 gold triplets, 5-fold StratifiedGroupKFold (no fine-tuning needed)
- [x] Build TF-IDF + Logistic Regression baseline on same test set
- [x] Compare PyABSA vs TF-IDF+LR: per-aspect F1, macro F1, Spearman correlation with star rating
- [ ] Run second extraction pass with aspect seed list to catch aspects PyABSA misses

**Canonical aspects (9):** battery, camera, display, software, build, performance, connectivity, audio, charging (defined in `src/absa/pyabsa_runner.py` with full synonym dictionary)

**Why it matters:** ABSA produces the multivariate sentiment signals that feed into Phase 2 aggregation and Phase 3 drift detection. Without reliable aspect scores, the LSTM-AE has nothing meaningful to learn from.

**What to avoid:**
- Do NOT assume zero-shot will work -- PyABSA is trained on restaurant/laptop data, expect 15-30pt F1 drop on smartphones
- Do NOT skip the TF-IDF baseline -- ML-vs-DL comparison is required by the rubric
- Do NOT use `ast.literal_eval()` on the features column -- it's pipe-separated text
- Test the aspect lexicon on ~20 reviews manually before batch processing -- bad keywords propagate through the entire pipeline

**Fallback:** InstructABSA (Scaria et al., NAACL 2024) if PyABSA is fundamentally unsuitable after fine-tuning.

---

### Phase 2: Temporal Aggregation

**Goal:** Build multivariate time series per product. These become the input sequences for the LSTM-AE and the comparable series for PELT/CUSUM.

**Tasks:**
- [x] Group by `parent_asin` + calendar month (not 30-day windows)
- [x] Compute per month: raw mean sentiment, mention count, review count, verified ratio per aspect
- [x] Build TWO signal sets: (a) PyABSA aspect scores with shrinkage+MAD, (b) star ratings baseline
- [x] Shrinkage (k=5) for sparse months: n=0 masked, n=1-2 shrunk, n>=3 raw
- [x] Median/MAD normalize per product per aspect (MAD floor=0.1, NOT z-score)
- [x] Output to `data/timeseries/` (328 eligible products with 24+ months)
- [x] QC: shrinkage scatter, coverage heatmaps, case study timelines, control ASIN selected

**Why it matters:** The LSTM-AE needs fixed-length multivariate sequences. PELT and CUSUM need comparable univariate/multivariate series. Both consume what this phase produces.

**What to avoid:**
- Do NOT normalize globally across products -- high-volume products dominate
- Do NOT interpolate gaps >2 months -- creates misleading aggregates
- Check for products where review volume drops to near-zero mid-series

**Stationarity note:** Product aging creates natural downward trends. Run PELT on both raw and differenced series as sensitivity check. Run ADF test on case study products.

---

### Phase 3: Drift Detection -- Core Evaluation

**Goal:** Detect sentiment drift using the LSTM-Autoencoder as the primary DL detector, and compare against statistical baselines (PELT, CUSUM). This comparison is the centrepiece of the project.

**Tasks:**
- [ ] Build sliding window sequences from Phase 2 aspect-sentiment time series for LSTM-AE input
- [ ] Implement LSTM-AE in `src/drift/lstm_ae.py`: encoder (2-layer LSTM, hidden=64, dropout=0.2) → 32-dim latent → decoder (mirror)
- [ ] Train LSTM-AE on NORMAL data only -- if a product is already drifting during training, the AE learns drift as "normal"
- [ ] Train with MSE reconstruction loss. Fit distribution to training reconstruction errors, set threshold (e.g. 95th percentile)
- [ ] Log per-dimension reconstruction errors -- this tells you which aspect the AE struggled to reconstruct (feeds Phase 4)
- [ ] Implement PELT via `ruptures` (CostRank, nonparametric) in `src/drift/pelt.py`
- [ ] Implement CUSUM in `src/drift/cusum.py` as sequential baseline
- [ ] Validate all three methods on synthetic signals first (ruptures has built-in generators)
- [ ] Tune LSTM-AE window length, hidden size, and anomaly threshold on validation set
- [ ] Tune PELT penalty and CUSUM threshold/drift parameters on same validation products
- [ ] Build comparison table: LSTM-AE vs PELT vs CUSUM -- precision, recall, F1, detection delay, agreement/disagreement
- [ ] Inspect disagreement cases with aspect deltas and sample reviews

**The "money comparison":** Where does the LSTM-AE detect drift that PELT/CUSUM miss? Where are the statistical baselines cleaner? This is the critical evaluation the rubric rewards.

**Why it matters:** This directly addresses LO4 -- "design and evaluate deep learning models." The LSTM-AE is the DL model; PELT/CUSUM are the baselines. Honest comparison of where DL helps and where it doesn't demonstrates the critical reflection markers want to see.

**What to avoid:**
- Do NOT use CostL2 for PELT -- sentiment scores are bounded and multimodal. Use CostRank.
- Do NOT train the LSTM-AE on data that already contains drift -- it learns drift as "normal"
- Too-low PELT penalty = false positives. Too-high = misses real drifts. Cross-validate.
- Sliding window stride=1 (shift by 1 month). Stride=W gives choppy results.
- If sequence length 6 (monthly, W=6) gives weak LSTM-AE results, try biweekly aggregation (sequence length 12) or 12-month windows.
- Document all hyperparameters explicitly: LSTM-AE threshold, PELT penalty, CUSUM drift/threshold.

---

### Phase 4: Attribution & Explainability

**Goal:** Explain what aspects drove each detected drift event. Provide token-level attribution.

**Tasks:**
- [ ] At each detected drift: compute mean aspect sentiment in [t-3, t] vs [t, t+3]
- [ ] Rank aspects by absolute delta
- [ ] Cross-reference with LSTM-AE per-dimension reconstruction error -- do they agree on which aspect drove the drift?
- [ ] Pull 5-10 sample reviews from drift window as sanity check
- [ ] Run Captum IntegratedGradients on PyABSA for per-token attribution
- [ ] Visualise as heatmaps over input tokens
- [ ] Handle edge cases: drifts near timeline start/end need shorter comparison windows

**Why it matters:** Attribution makes drift detections actionable. "Battery sentiment dropped 0.9" means nothing without a quote like "battery dies after 2 hours now." Captum heatmaps make excellent presentation visuals.

**What to avoid:**
- If multiple aspects drift simultaneously, they may be correlated (e.g., battery + charger). Discuss this rather than treating as independent.
- Do NOT oversell attribution -- no ground-truth aspect labels exist. Call it weakly supervised.
- If LSTM-AE per-dimension error and aspect delta disagree, that's interesting -- discuss why rather than hiding it.

---

### Phase 5: Dashboard & Presentation

**Goal:** Interactive dashboard + 15-minute presentation with backup video.

**Tasks:**
- [ ] Pre-compute ALL predictions as CSVs -- dashboard loads results, NOT live inference
- [ ] Include a model comparison view (LSTM-AE vs PELT vs CUSUM) -- this exists for the markers
- [ ] Record backup video. Never rely on live demo alone.
- [ ] Test on presentation machine beforehand.

**Presentation narrative:** "Products drift. Star ratings are too coarse to tell you why. We built a system that extracts aspect-level sentiment, aggregates it over time, and detects drift using both statistical and deep-learning methods. Here is how they compare."

- Every chart slide: one-sentence takeaway in the title
- End with 3-4 specific deployment recommendations for IntelliSys

---

## Evaluation Targets

| Component | Metric | Target |
|-----------|--------|--------|
| ABSA (PyABSA) | Per-aspect F1 | **0.883 CV achieved** [0.826, 0.934] (5-fold CV, no fine-tuning needed) |
| ABSA baseline | TF-IDF+LR same metrics | 0.314 (DL advantage confirmed: +61.3pp) |
| LSTM-AE | Precision/Recall/F1 on synthetic + real | Compare against PELT/CUSUM |
| PELT | Precision/Recall/F1 on synthetic | Statistical baseline |
| CUSUM | Same + detection delay | Sequential baseline |
| Overall | Qualitative case studies | 5-10 products validated against known events |

---

## Ethics Checklist

- [ ] **Privacy:** Aggregate product-level signals only, no individual profiling. GDPR compliant.
- [ ] **Bias:** Report verified vs unverified sentiment separately. Acknowledge Amazon demographic skew.
- [ ] **Misuse:** Fake reviews could trigger false alerts. Mitigate with volume thresholds + surge detection.
- [ ] **Transparency:** All detections explainable via aspect attribution. No black-box predictions.
- [ ] **Reliability:** Weakly supervised -- human review before business action.
- [ ] **Environment:** All inference local. BERT ~110M params. LSTM-AE lightweight. PELT/CUSUM CPU-only.

---

## Key References

| Reference | Use |
|-----------|-----|
| Yang & Li (2023). PyABSA. arXiv:2208.01368 | ABSA framework |
| Killick et al. (2012). PELT. JASA 107(500) | Statistical changepoint baseline |
| Page (1954). CUSUM. Biometrika 41(1/2) | Sequential baseline |
| Hou et al. (2024). Amazon Reviews 2023. arXiv:2403.03952 | Dataset |
| Truong et al. (2020). Offline CPD survey. Signal Processing 167 | Justifies method choices |
| Kokhlikyan et al. (2020). Captum. arXiv:2009.07896 | Explainability |
| Sundararajan et al. (2017). Integrated Gradients. ICML 2017 | Attribution method |
| Scaria et al. (2024). InstructABSA. NAACL 2024 | ABSA fallback |
