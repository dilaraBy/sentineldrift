<div align="center">

# SentinelDrift

### Aspect-Based Sentiment Analysis and Temporal Drift Detection for product reviews

*When star ratings are too late.*

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%2012.8-EE4C2C?logo=pytorch&logoColor=white)
![PyABSA](https://img.shields.io/badge/PyABSA-ABSA-6E40C9)
![React](https://img.shields.io/badge/React-TypeScript-61DAFB?logo=react&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

</div>

![SentinelDrift Command Center dashboard](results/dashboard/command-center.png)

A group project for detecting product sentiment drift at the aspect level. SentinelDrift reads Amazon smartphone reviews, extracts sentiment for specific product aspects such as battery, charging, display and software, aggregates those signals into monthly time series, and flags when an aspect starts to slide. It compares deep-learning and statistical drift detectors honestly, without pretending the deep model won everywhere.

Built for the University of Warwick WM9B7 AI and Deep Learning module, 2026, against a client brief from IntelliSys Ltd.

**Stack:** Python, PyABSA, scikit-learn, PyTorch, ruptures, Captum, React, TypeScript.

## The problem

Star ratings tell a company that something has gone wrong. They rarely explain what changed, when it changed, or which aspect caused the shift. Two phones can both sit at four stars while one has a rising battery problem and the other a camera one. A single overall number hides too much.

SentinelDrift treats this as an aspect-level monitoring problem. Find the aspect, track it over time, and surface the drift early enough that a team can act before returns spike.

## The approach

The pipeline runs in four stages.

1. **Clean.** Filter the Amazon Reviews 2023 smartphone subset into an analysis-ready corpus of 312,100 reviews across 1,501 products.
2. **ABSA.** Detect mentions of nine product aspects and classify the sentiment around each one, using PyABSA, with a TF-IDF and Logistic Regression baseline for comparison.
3. **Aggregate.** Turn aspect-sentiment predictions into monthly product-level time series. Sparse months are handled with shrinkage and robust Median/MAD normalisation, rather than treating every product-month-aspect cell as equally certain.
4. **Detect and explain.** Compare a lightweight LSTM autoencoder against CUSUM and PELT, then explain each detected event by ranking aspects on their before-and-after sentiment change.

A React and TypeScript dashboard wraps the output into an analyst workflow with portfolio alerts, product pulse, root-cause evidence, and system-health views.

## The dashboard

Four views, built for an analyst rather than a notebook reader. Command Center is the portfolio triage screen shown above. Product Pulse plots aspect sentiment over time with the detected drift windows shaded. Root Cause ranks the aspects behind each event and pairs them with the actual review evidence. System Health holds the model scoreboard and reliability checks.

![SentinelDrift Root Cause view](results/dashboard/root-cause.png)

## Results

We did not let the deep model win by default. The honest read is that deep learning earned its place in aspect extraction, and the statistical baseline was stronger for drift detection.

**ABSA**, on the gold-labelled evaluation set (stratified grouped 5-fold cross-validation):

| Model | Macro F1 | Weighted F1 |
|-------|:--------:|:-----------:|
| PyABSA (FAST-LSA-T-V2) | 0.82 | 0.86 |
| TF-IDF + Logistic Regression | 0.30 | 0.44 |

The gap is statistically significant (McNemar p close to 0). The baseline has no way to say "aspect not present", so it cannot reliably link sentiment to a specific aspect and falls apart on the harder classes.

![ABSA model comparison](results/absa/model_comparison.png)

**Drift detection**, on a 200-case synthetic benchmark covering step, gradual, transient and multi-aspect drift:

| Method | Recall | Mean detection delay | Events per product |
|--------|:------:|:--------------------:|:------------------:|
| CUSUM | 0.57 | 1.11 | 4.71 |
| LSTM autoencoder | 0.34 | 0.69 | 4.63 |
| PELT | 0.16 | 0.65 | 1.10 |
| Star rating only | 0.01 | 1.50 | 0.40 |

CUSUM had the stronger recall, and we say so. The LSTM autoencoder's value was firing about 1.6 times faster when it did detect, and localising drift to specific aspects through reconstruction error. That is reported plainly, not polished into a victory lap. The result is more credible for it.

![Drift detection comparison](results/drift/money_comparison.png)

The pipeline surfaces the known Google Nexus 6P battery and bootloop decline and attributes it to the right aspects.

![Nexus 6P case study](results/drift/trinity_Nexus_6P_drift.png)

## What we would do differently

We would make the gold-label process stronger. The ABSA evaluation rests on a small labelled set, so the next version should use double-labelling, inter-annotator agreement, and a larger sample across weaker aspects like build, connectivity and software.

We would also test a domain-tuned ABSA model on smartphone reviews instead of relying on a model trained mostly outside this domain. PyABSA performed well, but missed aspects are still a blind spot, and aspect-detection recall matters as much as polarity classification.

On the product side, we would add competitor and category baselines. If software sentiment drops across every phone in the same month, that is probably an ecosystem event, not a defect in one product. A real monitoring tool needs that distinction before it asks a team to investigate.

## Project structure

```
sentineldrift/
├── data/                # processed reviews and monthly time series (raw not committed)
├── notebooks/           # 00_eda, 01_absa, 02_aggregation, 03_drift, 04_explainability
├── src/
│   ├── data/            # load, preprocess, aggregate
│   ├── absa/            # PyABSA runner and TF-IDF baseline
│   ├── drift/           # lstm_ae.py, pelt.py, cusum.py
│   └── explain/         # aspect delta, reconstruction decomposition, Captum IG, evidence, export
├── dashboard/react/     # React and TypeScript dashboard
├── scripts/             # standalone utilities
├── tests/               # pytest suite for the explain module
├── results/             # figures and metrics
├── presentation/        # architecture diagrams and speaker notes
├── docs/                # design docs, plans, ethics
├── environment.yml      # conda environment spec
├── setup_env.ps1        # automated Windows and Anaconda setup
└── references.bib       # BibTeX for all cited methods
```

## Setup

Model checkpoints are not committed. PyABSA downloads the English ABSA checkpoint automatically on first run, so there is nothing to fetch by hand.

Automated, on Windows with Anaconda:

```powershell
powershell -ExecutionPolicy Bypass -File setup_env.ps1
```

Manual:

```bash
conda env create -f environment.yml
conda activate sentineldrift

# PyTorch with CUDA 12.8, kept out of environment.yml so its custom index does not break pip resolution
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

python -c "import nltk; nltk.download('punkt_tab')"
```

Run the notebooks in order, from `notebooks/00_eda.ipynb` through `04_explainability.ipynb`, or rely on `src/bootstrap.py`, which runs any missing upstream phases for you.

Dashboard:

```bash
cd dashboard/react
npm install
npm run dev
```

## Team and contributions

This was a group project, and every member contributed substantially. Commit counts in this repository under-represent some of us, because a lot of the work happened on one shared workstation under GPU constraints. The table below is the accurate record.

| Member | GitHub | Area | Contributions |
|--------|--------|------|---------------|
| Alex Young | [@Ayoung-14](https://github.com/Ayoung-14) | Data lead | EDA and cleaning, monthly aggregation, dashboard and slides |
| Ghulam Ahmed | [@TheGhulam](https://github.com/TheGhulam) | Modelling | ABSA evaluation, gold-label validation |
| Dilara Bayram | [@dilaraBy](https://github.com/dilaraBy) | Modelling | LSTM autoencoder architecture, threshold tuning |
| Ubay Alshamali | [@BOBMSH](https://github.com/BOBMSH) | Baselines | PELT and CUSUM, synthetic benchmark design |
| Adam Okeahalam | [@AdamOkeah](https://github.com/AdamOkeah) | Explainability | Aspect-delta ranking, case-study curation |
| Nicholas Saremi | [@vm20381](https://github.com/vm20381) | Business framing | IntelliSys recommendations, risk and ethics narrative |

## Dataset and citation

This project uses the Amazon Reviews 2023 dataset, Cell Phones and Accessories subset, from the McAuley Lab, released under the MIT licence. If you build on this work, please cite:

> Hou, Y., Li, J., He, Z., Yan, A., Chen, X., and McAuley, J. (2024). *Bridging Language and Items for Retrieval and Recommendation.* arXiv:2403.03952.

Full BibTeX for every method, including PyABSA, PELT, CUSUM, Captum and Integrated Gradients, is in [`references.bib`](references.bib).

## License

Released under the [MIT License](LICENSE), 2026, the SentinelDrift team.
