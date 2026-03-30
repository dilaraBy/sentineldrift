# SentinelDrift -- Project Direction

> WM9B7 AI & Deep Learning | IntelliSys Ltd. | Due: WC 20 April 2026
> Last updated: 30 March 2026

---

## The Problem

Mobile phone manufacturers discover product quality issues too late -- after return spikes or social media blowups. SentinelDrift detects **when** product sentiment shifts, **which aspects** (battery, camera, screen, software) drive it, and surfaces this through an interactive dashboard. For IntelliSys, this is a deployable AI monitoring service.

**The core question we answer:** Does deep-learning-based aspect sentiment extraction improve drift detection over simple star ratings?

---

## Data Pipeline Contract

All downstream work consumes these files. Do not modify them -- regenerate by rerunning `00_eda.ipynb`.

| File | Path | Rows | Cols | Content |
|------|------|------|------|---------|
| Clean reviews (parquet) | `data/processed/smartphone_reviews_clean.parquet` | 259,545 | 13 | Canonical dataset for all phases |
| Clean reviews (csv.gz) | `data/processed/cellphone_reviews_clean.csv.gz` | 259,545 | 13 | Same data, compressed text format |
| Product density | `data/processed/product_density.csv` | 1,501 | 5 | Per-product review density metrics |
| Drift scores | `data/processed/drift_scores.csv` | 84 | 7 | Dense products with drift statistics |
| Case study ASINs | `data/processed/case_study_asins.txt` | 5 | 1 | Selected products for deep analysis |

**Schema (13 columns):** `user_id`, `review_text`, `rating`, `timestamp`, `parent_asin`, `verified_purchase`, `helpful_vote`, `product_title`, `split`, `store`, `categories`, `features`, `description`

**Cleaning applied (in `00_eda.ipynb`):**
- Product title keyword filtering (accessories removed)
- HTML entity decoding + URL removal
- Null/empty/short text (<10 tokens) removed
- Deduplication on (user_id, parent_asin, review_text, timestamp)
- Non-English reviews removed (langdetect)
- Negative helpful_vote clamped to 0
- Product-adaptive surge detection: threshold = max(50, 10 * product_median_daily)

**Density filter (analysis only, NOT applied to export):**
- 12+ active months AND avg 5+ reviews per active month AND max gap ≤ 6 months
- 84 products pass → used for drift analysis and case study selection
- Full 1,501-product dataset exported for ABSA and downstream use

---

## Scope Decisions

### What's IN

| Component | Why |
|-----------|-----|
| **PyABSA** (FAST-LCF-ATEPC) | Primary DL model. BERT backbone enables Captum explainability. |
| **TF-IDF + Logistic Regression** | ML baseline for critical ML-vs-DL comparison (required by rubric). |
| **PELT** (ruptures, CostRank) | Primary changepoint detector. Well-cited, optimal, fast. |
| **CUSUM** | Sequential baseline. Adds "online early warning" angle. |
| **Captum IntegratedGradients** | Token-level explainability on PyABSA. |
| **Aspect delta ranking** | Lightweight attribution at detected changepoints. |
| **Streamlit + Plotly** | Dashboard for presentation demo. Pre-computed CSVs only. |

### What's CUT (mention in "Future Work" slide only)

| Component | Why Cut |
|-----------|---------|
| RAG (FAISS + Ollama) | Engineering overhead too high for remaining time. |
| BOCPD | Hyperparameter sensitivity on non-stationary data. PELT vs CUSUM already covers methodology contrast. |
| LSTM-Autoencoder | Sequence length 6 (monthly windows) too short for LSTM to learn meaningful patterns. PyABSA already provides DL for LO4. |
| React dashboard | Redundant with Streamlit. |

---

## Pipeline & Phases

```
Phase 0: EDA & Cleaning .............. DONE (00_eda.ipynb)
Phase 1: ABSA ........................ IN PROGRESS (01_absa.ipynb)
Phase 2: Temporal Aggregation ........ TODO (02_aggregation.ipynb)
Phase 3: Drift Detection ............. TODO (03_drift_detection.ipynb)
Phase 4: Attribution ................. TODO (04_explainability.ipynb)
Phase 5: Dashboard + Presentation .... TODO
```

### Phase 0: EDA & Cleaning -- DONE

**Status:** Complete. Go/no-go gate passed -- 54 of 84 dense products show statistically significant drift.

**Output:** Clean dataset + density metrics + drift scores + 5 case study ASINs.

---

### Phase 1: ABSA -- Next Up (Highest Risk)

**Goal:** Extract per-aspect sentiment from review text. Compare DL (PyABSA) vs ML (TF-IDF+LR).

**What to do:**
- [ ] Run PyABSA zero-shot on ~100 sample reviews, inspect outputs manually
- [ ] Label 400+ review-aspect-sentiment triplets (shared across team)
- [ ] Evaluate zero-shot per-aspect F1. If < 0.65, fine-tune with labelled data
- [ ] Build TF-IDF + Logistic Regression baseline on same test set
- [ ] Compare PyABSA vs TF-IDF+LR: per-aspect F1, macro F1, Spearman correlation with star rating
- [ ] Run second extraction pass with aspect seed list to catch aspects PyABSA misses

**Aspect seed list:** battery, camera, display/screen, software/OS, build quality, 5G, fingerprint sensor, charging, speaker

**Why it matters:** PyABSA aspect scores are the INPUT to Phase 2 aggregation and the basis for the "money comparison" in Phase 3.

**What to avoid:**
- Do NOT assume zero-shot will work -- PyABSA is trained on restaurant/laptop data, expect 15-30pt F1 drop on smartphones
- Do NOT skip the TF-IDF baseline -- the ML-vs-DL comparison is explicitly required by the rubric
- Do NOT use `ast.literal_eval()` on the features column -- it's pipe-separated text, not a Python list
- Test the aspect lexicon manually on ~20 reviews before batch processing -- bad keywords propagate errors through the entire pipeline

**Fallback:** InstructABSA (T5-based, Scaria et al. NAACL 2024) if PyABSA is fundamentally unsuitable after fine-tuning. Last resort -- seq2seq complicates Captum IG.

---

### Phase 2: Temporal Aggregation

**Goal:** Build multivariate time series per product with TWO parallel signals.

**What to do:**
- [ ] Group by `parent_asin` + 30-day window
- [ ] Compute per window: mean sentiment, std, review count, per-aspect means, verified purchase ratio
- [ ] Build TWO signal sets: (a) raw star ratings, (b) PyABSA aspect scores
- [ ] Interpolate single-month gaps (linear). Mask gaps >2 months -- do NOT interpolate
- [ ] Z-score normalize per feature, per product (NOT globally)
- [ ] Output to `data/timeseries/`
- [ ] Spot-check 3-5 products against raw data

**Why it matters:** These time series are the direct input to PELT and CUSUM in Phase 3. The dual-signal approach enables the core comparison.

**What to avoid:**
- Do NOT normalize globally across products -- high-volume products dominate
- Do NOT interpolate gaps >2 months -- creates misleading aggregates
- Check for products where review volume drops to near-zero mid-series

**Stationarity notes:** Product aging creates natural downward trends. Run PELT on both raw and differenced series as sensitivity check. Consider ADF test on case study products.

---

### Phase 3: Drift Detection -- The Intellectual Core

**Goal:** Detect changepoints. Compare PELT-on-ratings vs PELT-on-ABSA. This comparison IS the critical evaluation.

**What to do:**
- [ ] Implement PELT via `ruptures` (CostRank, nonparametric) -- 5-7 lines
- [ ] Implement CUSUM as sequential baseline
- [ ] Run both on synthetic signals first (ruptures has built-in generators)
- [ ] Run PELT on raw star rating time series → `changepoints_ratings`
- [ ] Run PELT on ABSA sentiment time series → `changepoints_absa`
- [ ] Run CUSUM on both for comparison
- [ ] Tune PELT penalty on 3-5 manually inspected products
- [ ] Build comparison table: where do methods agree/disagree? Where does ABSA catch drift earlier?
- [ ] Compute precision/recall/F1 on synthetic data. Report detection delay.

**The "money slide":** Find a product where PELT-on-ABSA detects drift 2-4 weeks before PELT-on-ratings, and aspect delta reveals which feature drove it. This is the finding that proves DL adds value.

**Why it matters:** This phase produces the core evidence for the rubric's "critical evaluation" criterion. Even if PELT-on-ratings and PELT-on-ABSA agree everywhere, that's a valid finding to report honestly.

**What to avoid:**
- Do NOT use CostL2 for PELT -- sentiment scores are bounded and often multimodal. Use CostRank (nonparametric). CostRbf only as sensitivity analysis.
- Too-low PELT penalty = false positives everywhere. Too-high = misses real drifts. Cross-validate.
- For CUSUM, document the threshold and drift parameters used.

---

### Phase 4: Attribution & Explainability

**Goal:** Explain what aspects drove each detected drift. Provide token-level attribution.

**What to do:**
- [ ] At each changepoint: compute mean aspect sentiment in [t-3, t] vs [t, t+3]
- [ ] Rank aspects by absolute delta
- [ ] Pull 5-10 sample reviews from drift window as sanity check
- [ ] Run Captum IntegratedGradients on PyABSA for per-token attribution
- [ ] Visualise as heatmaps over input tokens
- [ ] Handle edge cases: drifts near timeline start/end need shorter windows

**Why it matters:** Aspect attribution + sample reviews make drift detections actionable for IntelliSys. Captum heatmaps make excellent presentation visuals.

**What to avoid:**
- If multiple aspects drift simultaneously, they may be correlated (e.g., battery + charger). Discuss this rather than treating as independent.
- Do NOT oversell attribution -- no ground-truth aspect labels exist. Call it weakly supervised.

---

### Phase 5: Dashboard & Presentation

**Goal:** Interactive Streamlit dashboard + 15-minute presentation with backup video.

**Dashboard pages (must-have):**

| Page | Content |
|------|---------|
| Portfolio Overview | Product list with traffic-light health status. Filter by brand, sort by drift severity. |
| Time Series | Per-product sentiment trajectory + drift markers + review volume + aspect breakdown. |
| Drift Drill-Down | Click drift point → top aspects + sample reviews + Captum heatmap. |
| Model Comparison | PELT-on-ratings vs PELT-on-ABSA side-by-side. Metrics. **This page exists for the markers.** |

**Critical rules:**
- Pre-compute ALL predictions as CSVs. Dashboard loads results, NOT live inference.
- Record backup video by April 15. Never rely on live demo alone.
- Test on presentation machine beforehand.
- Use `@st.cache_data` and session state.

**Presentation (15 min + 5 min Q&A):**
- Narrative: "Products drift. Star ratings are too coarse to tell you why. We built a system that detects WHEN and WHICH aspects, then compared whether DL actually adds value."
- Every chart slide: one-sentence takeaway in the title
- End with 3-4 specific deployment recommendations for IntelliSys

---

## Evaluation Targets

| Component | Metric | Target |
|-----------|--------|--------|
| ABSA (PyABSA) | Per-aspect F1 | > 0.65 after fine-tuning |
| ABSA baseline | TF-IDF+LR same metrics | Show DL improvement margin |
| Changepoint (PELT) | Precision/Recall/F1 on synthetic | Precision > 0.7, Recall > 0.6 |
| Detection delay | Timesteps after true changepoint | < 2 months |
| Overall | Qualitative case studies | 5-10 products validated against known events |

---

## Ethics Checklist (required by rubric)

- [ ] **Privacy:** Aggregate product-level signals only, no individual profiling. GDPR compliant.
- [ ] **Bias:** Report verified vs unverified sentiment separately. Acknowledge Amazon demographic skew.
- [ ] **Misuse:** Fake reviews could trigger false alerts. Mitigate with volume thresholds + surge detection.
- [ ] **Transparency:** All detections explainable via aspect attribution. No black-box predictions.
- [ ] **Reliability:** Weakly supervised -- human review before business action.
- [ ] **Environment:** All inference local. BERT ~110M params. PELT/CUSUM CPU-only.

---

## Key References

| Reference | Use |
|-----------|-----|
| Yang & Li (2023). PyABSA. arXiv:2208.01368 | ABSA framework |
| Killick et al. (2012). PELT. JASA 107(500) | Changepoint detection |
| Page (1954). CUSUM. Biometrika 41(1/2) | Sequential baseline |
| Hou et al. (2024). Amazon Reviews 2023. arXiv:2403.03952 | Dataset |
| Truong et al. (2020). Offline CPD survey. Signal Processing 167 | Justifies PELT choice |
| Kokhlikyan et al. (2020). Captum. arXiv:2009.07896 | Explainability |
| Sundararajan et al. (2017). Integrated Gradients. ICML 2017 | Attribution method |
| Adams & MacKay (2007). BOCPD. arXiv:0710.3742 | Considered alternative (cite in future work) |
| Scaria et al. (2024). InstructABSA. NAACL 2024 | ABSA fallback |
