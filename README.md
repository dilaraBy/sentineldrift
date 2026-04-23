# SentinelDrift

**Aspect-Based Sentiment Analysis (ABSA) + Temporal Drift Detection for product reviews.**

SentinelDrift monitors how customer sentiment shifts over time at the aspect level (e.g., battery life, customer service, price) and surfaces statistically significant change points — giving product and ops teams early warning of emerging issues.

## Dataset & citation

This project uses the **Amazon Reviews 2023** dataset (smartphone / Cell Phones & Accessories subset) released by the McAuley Lab under the **MIT licence**. If you reuse this work, cite:

> Hou, Y., Li, J., He, Z., Yan, A., Chen, X., & McAuley, J. (2024). *Bridging Language and Items for Retrieval and Recommendation.* arXiv:2403.03952.

Full BibTeX for all methods (PyABSA, PELT, CUSUM, Captum, IG, InstructABSA) is in [`references.bib`](references.bib).

---

## Project Structure

```
sentineldrift/
├── data/
│   ├── raw/            # raw downloads (not committed)
│   ├── processed/      # filtered, deduplicated, density-filtered
│   └── timeseries/     # Phase 2 aggregated monthly Parquet files
├── notebooks/
│   ├── 00_eda.ipynb
│   ├── 01_absa.ipynb
│   ├── 02_aggregation.ipynb
│   ├── 03_drift_detection.ipynb
│   └── 04_explainability.ipynb
├── src/
│   ├── data/           # load, preprocess, aggregate
│   ├── absa/           # PyABSA runner + TF-IDF baseline
│   ├── drift/          # PELT, CUSUM, LSTM-AE
│   ├── explain/        # aspect delta, LSTM-AE recon decomposition, Captum IG, review evidence, export
│   ├── bootstrap.py    # auto-runs upstream phases if outputs are missing
│   └── utils.py
├── dashboard/
│   └── react/          # React + TypeScript dashboard (Command Center, Product Pulse, Root Cause, System Health)
├── scripts/            # standalone utilities (export_ig_demo.py, generate_dashboard_data.py)
├── tests/              # pytest suite (explain module)
├── models/             # saved checkpoints (not committed)
├── results/            # figures and metrics
├── presentation/       # architecture diagrams and speaker notes
├── docs/               # design docs, guides, ethics
├── environment.yml     # conda environment spec
├── setup_env.ps1       # automated environment setup (Windows/Anaconda)
├── requirements.txt    # pip dependencies
├── references.bib      # BibTeX for all cited methods
└── workstation.md      # workstation-specific setup notes
```

## Setup

> **Workstation note:** Anaconda is pre-installed. Direct `pip` is blocked by Group Policy — use `python -m pip` or `conda run` as shown below. See `workstation.md` for full details.

### Option A: Automated setup (recommended)

```powershell
powershell -ExecutionPolicy Bypass -File setup_env.ps1
```

This creates the conda environment, installs PyTorch with CUDA 12.8, downloads NLTK data, and verifies GPU + imports.

### Option B: Manual setup

**1. Create the environment from `environment.yml`:**

```powershell
conda env create -f environment.yml
```

> If `conda create` fails with permission errors, redirect cache to your user space first:
> ```powershell
> conda config --add pkgs_dirs C:\Users\<your_username>\.conda\pkgs
> conda config --add envs_dirs C:\Users\<your_username>\.conda\envs
> ```

**2. Install PyTorch with CUDA 12.8 (required for RTX PRO 5000 / Blackwell):**

```powershell
conda run -n sentineldrift python -m pip install torch torchvision torchaudio `
    --index-url https://download.pytorch.org/whl/cu128 `
    --extra-index-url https://pypi.org/simple
```

> PyTorch is not in `environment.yml` because the custom `--index-url` would break pip resolution for other packages. This step is mandatory.

**3. Download NLTK data:**

```powershell
conda run -n sentineldrift python -c "import nltk; nltk.download('punkt_tab')"
```

**4. Verify GPU and imports:**

```powershell
conda run -n sentineldrift python -c "import torch; print(torch.__version__, torch.version.cuda); print('GPU:', torch.cuda.get_device_name(0))"
conda run -n sentineldrift python -c "import torch, transformers, pyabsa, streamlit; print('All imports OK')"
```

### Activating the environment

If `conda activate` leaves you on base Python in VS Code PowerShell, run the hook manually each session:

```powershell
& "C:\ProgramData\anaconda3\shell\condabin\conda-hook.ps1"
conda activate sentineldrift
```

Or bypass activation entirely with `conda run -n sentineldrift <command>`.

### Launch Jupyter

In Anaconda Navigator: **Home tab → select `sentineldrift` from the "Applications on" dropdown → Launch Jupyter Notebook.**

Or from the terminal:

```powershell
conda run -n sentineldrift jupyter notebook
```

## Usage

```bash
# React dashboard
cd dashboard/react && npm install && npm run dev
```

## Pipeline Overview

1. **Phase 1 — ABSA**: Extract aspect-sentiment pairs using PyABSA (zero-shot + fine-tuned) and a TF-IDF/LogReg baseline.
2. **Phase 2 — Aggregation**: Group reviews into calendar months; apply shrinkage and Median/MAD normalisation per product per aspect.
3. **Phase 3 — Drift Detection**: Run LSTM-AE (DL) and compare against PELT + CUSUM (statistical baselines).
4. **Phase 4 — Explainability**: Rank aspects by before/after sentiment delta; decompose LSTM-AE reconstruction error by aspect.
5. **Dashboard**: Interactive React dashboard with Command Center, Product Pulse, Root Cause, and System Health views + embedded 26-slide presentation tutorial.
