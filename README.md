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

> **Workstation note:** Anaconda is pre-installed. Direct `pip` is blocked by Group Policy — use `python -m pip` or `conda run` as shown below.

### 1. Create and activate the environment

```bash
conda create -n sentineldrift python=3.11 -y
conda activate sentineldrift
```

If `conda activate` leaves you on base Python in VS Code PowerShell, run the hook manually each session:

```powershell
& "C:\ProgramData\anaconda3\shell\condabin\conda-hook.ps1"
conda activate sentineldrift
```

Or use `conda run` to bypass activation entirely (see steps below).

> If `conda create` fails with permission errors, redirect cache to your user space first:
> ```bash
> conda config --add pkgs_dirs C:\Users\<your_username>\.conda\pkgs
> conda config --add envs_dirs C:\Users\<your_username>\.conda\envs
> ```

### 2. Install packages

```bash
conda run -n sentineldrift python -m pip install -r requirements.txt
```

### 3. Sanity check

```bash
conda run -n sentineldrift python -c "import torch, transformers, pyabsa, streamlit; print('All imports OK')"
```

### 4. Launch Jupyter

In Anaconda Navigator: **Home tab → select `sentineldrift` from the "Applications on" dropdown → Launch Jupyter Notebook.**

Or from the terminal:

```bash
conda run -n sentineldrift jupyter notebook
```

## Usage

```bash
# Streamlit dashboard
conda run -n sentineldrift streamlit run dashboard/streamlit/app.py

# React dashboard (choose one)
cd dashboard/react && npm install && npm run dev
```

## Pipeline Overview

1. **Phase 1 — ABSA**: Extract aspect-sentiment pairs using PyABSA (zero-shot + fine-tuned) and a TF-IDF/LogReg baseline.
2. **Phase 2 — Aggregation**: Bin reviews into 30-day windows; compute z-scored sentiment trends per aspect.
3. **Phase 3 — Drift Detection**: Run PELT, CUSUM, BOCPD, and LSTM-AE to flag change points.
4. **Phase 4 — Explainability**: Rank aspects by before/after delta; highlight token attributions via Captum.
5. **Dashboard**: Interactive Streamlit app with portfolio overview, time-series drill-down, and model comparison.
