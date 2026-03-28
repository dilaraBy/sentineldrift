# SentinelDrift

**Aspect-Based Sentiment Analysis (ABSA) + Temporal Drift Detection for product reviews.**

SentinelDrift monitors how customer sentiment shifts over time at the aspect level (e.g., battery life, customer service, price) and surfaces statistically significant change points — giving product and ops teams early warning of emerging issues.

---

## Project Structure

```
sentineldrift/
├── data/
│   ├── raw/            # raw CSVs (not committed)
│   ├── processed/      # filtered, deduplicated, density-filtered
│   └── timeseries/     # Phase 2 aggregated monthly CSVs
├── notebooks/
│   ├── 00_eda.ipynb
│   ├── 01_absa.ipynb
│   ├── 02_aggregation.ipynb
│   ├── 03_drift_detection.ipynb
│   └── 04_explainability.ipynb
├── src/
│   ├── data/           # load, preprocess, aggregate
│   ├── absa/           # PyABSA runner + TF-IDF baseline
│   ├── drift/          # PELT, CUSUM, BOCPD, LSTM-AE
│   ├── explain/        # aspect delta + Captum IntegratedGradients
│   └── utils.py
├── dashboard/          # Streamlit app
├── models/             # saved checkpoints (not committed)
├── results/            # figures and metrics
├── presentation/
└── docs/
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

```bash
# Run the Streamlit dashboard
streamlit run dashboard/app.py
```

## Pipeline Overview

1. **Phase 1 — ABSA**: Extract aspect-sentiment pairs using PyABSA (zero-shot + fine-tuned) and a TF-IDF/LogReg baseline.
2. **Phase 2 — Aggregation**: Bin reviews into 30-day windows; compute z-scored sentiment trends per aspect.
3. **Phase 3 — Drift Detection**: Run PELT, CUSUM, BOCPD, and LSTM-AE to flag change points.
4. **Phase 4 — Explainability**: Rank aspects by before/after delta; highlight token attributions via Captum.
5. **Dashboard**: Interactive Streamlit app with portfolio overview, time-series drill-down, and model comparison.
