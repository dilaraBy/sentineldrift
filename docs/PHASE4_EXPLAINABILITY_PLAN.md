# Phase 4 Explainability Notebook — Implementation Plan

> Multi-model consensus: Claude Opus 4.6 + GPT 5.2 (2 independent instances)
> Date: 9 April 2026 | Deadline: 20 April 2026

---

## Context

SentinelDrift Phases 0-3 are complete. We have:
- **312,100 clean reviews** with PyABSA aspect-sentiment predictions (F1=0.883)
- **328 products** with monthly 9-aspect time series (72% sparsity, shrinkage k=5, MAD normalization)
- **3 drift detectors** benchmarked on 200 semi-synthetic cases:
  - CUSUM: 62.5% recall, 0.95mo delay (best overall)
  - LSTM-AE: 46.0% recall, 0.41mo delay (fastest on transients)
  - PELT: 22.5% recall (weakest)
- **5 case study ASINs** + 1 control (Nexus 6P = primary)
- **LSTM-AE checkpoint** at `models/drift/lstm_ae/best_lstm_ae.pt`

**Phase 4 purpose:** For each detected drift event, explain WHICH aspects are driving it so companies know where to intervene. This is the actionable industrial value of the entire pipeline.

**Notebook 03 does NOT save detection results to disk** — only metrics.json, figures, and the model checkpoint. Notebook 04 must re-run detection scoring to get per-product events.

---

## Architecture: Approach C — Modular Library + Notebook Orchestration

Matches the pattern from all previous phases:
- `src/explain/` modules contain reusable computation
- `notebooks/04_explainability.ipynb` orchestrates, visualizes, and narrates
- Results saved to `results/explainability/` (parquets + JSON)
- Dashboard-ready JSON exported to `dashboard/data/`

---

## Step 1: Implement `src/explain/aspect_delta.py`

**File:** `src/explain/aspect_delta.py` (rewrite existing stub)

**Functions:**

```python
def compute_event_delta(
    monthly_df: pd.DataFrame,
    product: str,
    event_month: str,
    aspects: list[str],
    window: int = 3,
    min_obs: int = 2,
    score_col: str = "raw_mean_sentiment",
    count_col: str = "mention_count",
) -> pd.DataFrame:
    """
    Compute before/after aspect sentiment delta around a detected event.

    For each aspect:
    - pre_mean: mean sentiment in [event_month - window, event_month)
    - post_mean: mean sentiment in [event_month, event_month + window)
    - delta: post_mean - pre_mean
    - coverage: (obs_pre + obs_post) / (2 * window)
    - confidence: "high" if obs_pre >= min_obs AND obs_post >= min_obs, else "low"
    - mention_count_pre, mention_count_post: total mentions in each window

    IMPORTANT: Compute deltas on RAW sentiment (not normalized) for interpretability.
    Show normalized only for detector context.

    Edge cases:
    - Event near timeline start/end: clip window, flag as "partial_window"
    - Two events close together: caller handles (merge or shrink windows)

    Returns: DataFrame with columns [canonical_aspect, pre_mean, post_mean,
             delta, abs_delta, coverage, confidence, mention_count_pre,
             mention_count_post, obs_pre, obs_post, partial_window]
    """

def rank_aspects(deltas_df: pd.DataFrame) -> pd.DataFrame:
    """
    Sort aspects by |delta| descending. Annotate direction (deterioration/improvement).
    Tie-break by coverage, then mention_count.
    Returns: sorted DataFrame with added columns [rank, direction]
    """

def compute_all_events(
    monthly_df: pd.DataFrame,
    events_df: pd.DataFrame,
    aspects: list[str],
    **kwargs,
) -> pd.DataFrame:
    """
    Batch compute deltas for all events across all products.
    Returns: DataFrame with [parent_asin, event_month, detector, canonical_aspect, ...delta cols]
    """

def bootstrap_delta_ci(
    reviews_df: pd.DataFrame,
    absa_df: pd.DataFrame,
    product: str,
    event_month: str,
    aspect: str,
    window: int = 3,
    n_boot: int = 1000,
    ci: float = 0.95,
) -> dict:
    """
    Bootstrap CI for aspect delta by resampling individual reviews within windows.
    Only for flagship analyses (Nexus 6P).
    Returns: {delta, ci_lower, ci_upper, n_reviews_pre, n_reviews_post}
    """

def random_window_null(
    monthly_df: pd.DataFrame,
    product: str,
    aspects: list[str],
    window: int = 3,
    n_samples: int = 500,
) -> pd.DataFrame:
    """
    Generate null distribution of deltas from random window placements.
    Used to test whether observed event deltas are unusual.
    Returns: DataFrame of random deltas for comparison.
    """
```

**Key design decisions:**
- Use `raw_mean_sentiment` (not `norm_score`) for deltas — normalized values obscure magnitude
- Minimum observation rule: `min_obs=2` months per window side
- Coverage score shown alongside every delta
- Bootstrap CIs only for Nexus 6P (computational cost)

---

## Step 2: Implement `src/explain/recon_decompose.py`

**File:** `src/explain/recon_decompose.py` (new)

```python
def decompose_recon_error(
    model: nn.Module,
    monthly_df: pd.DataFrame,
    product: str,
    event_month: str,
    aspects: list[str],
    seq_len: int = 6,
    device: str = "cuda",
) -> pd.DataFrame:
    """
    Extract per-aspect reconstruction error from LSTM-AE at/around an event.

    Steps:
    1. Build the input window ending at event_month
    2. Forward pass through model
    3. Compute per-aspect squared error: err[a] = mask[a] * (x[a] - x_hat[a])^2
    4. Use LAST timestep errors (aligned with event month)

    Returns: DataFrame with [canonical_aspect, recon_error, mask, contribution_pct]
    where contribution_pct = err[a] / sum(err) * 100
    """

def compare_delta_recon(
    deltas_df: pd.DataFrame,
    recon_df: pd.DataFrame,
    top_k: int = 3,
) -> dict:
    """
    Compare aspect delta ranking with reconstruction error ranking.

    Returns: {
        top_k_delta: list[str],      # top-k aspects by |delta|
        top_k_recon: list[str],      # top-k aspects by recon error
        overlap: int,                 # size of intersection
        overlap_aspects: list[str],   # which aspects overlap
        agreement: str,               # "strong" if overlap >= 2, "partial" if 1, "none" if 0
        interpretation: str,          # human-readable explanation
    }
    """

def decompose_all_events(
    model: nn.Module,
    monthly_df: pd.DataFrame,
    events_df: pd.DataFrame,
    aspects: list[str],
    **kwargs,
) -> pd.DataFrame:
    """
    Batch decomposition for all LSTM-AE events across all products.
    """
```

**Key design decisions:**
- Use last-timestep error (aligns with "what changed at event month")
- Contribution = normalized share of total error (sums to 100%)
- Agreement metric: simple top-k overlap count (not Spearman — too complex for 11 days)
- Interpretation rules from multi-model consensus:
  - High |delta| + high contrib = strong confirmation
  - High |delta| + low contrib = shift is "normal" under learned dynamics
  - Low |delta| + high contrib = anomaly driven by shape/volatility, not level

---

## Step 3: Implement `src/explain/review_evidence.py`

**File:** `src/explain/review_evidence.py` (new)

```python
def select_quotes(
    reviews_df: pd.DataFrame,
    absa_df: pd.DataFrame,
    product: str,
    event_month: str,
    top_aspects: list[str],
    window: int = 3,
    n_quotes: int = 6,
    max_chars: int = 400,
) -> pd.DataFrame:
    """
    Select representative review quotes from drift windows.

    Strategy (per aspect):
    1. Filter reviews to post-window [event_month, event_month + window)
    2. Keep only reviews where ABSA detected the aspect
    3. Select:
       - 1 "representative" quote (sentiment closest to window median)
       - 1 "extreme" quote (most negative sentiment)
    4. Truncate to max_chars, preserve original casing
    5. Deduplicate near-identical reviews (cosine > 0.9 on TF-IDF)

    Returns: DataFrame with [parent_asin, event_month, canonical_aspect,
             review_text_snippet, sentiment_score, quote_type, review_month, stars]
    """

def keyword_evidence(
    reviews_df: pd.DataFrame,
    product: str,
    event_month: str,
    keywords: list[str],
    window: int = 3,
) -> dict:
    """
    Count keyword hits in pre vs post window. Return counts + sample quotes.

    Returns: {
        keyword: str,
        count_pre: int,
        count_post: int,
        ratio: float,
        sample_quote: str,
    }
    """

# Nexus 6P specific keywords (curated from known real-world issue)
NEXUS_6P_KEYWORDS = [
    "bootloop", "bricked", "stuck", "restart", "won't turn on",
    "RMA", "warranty", "replacement", "overheat", "battery drain",
    "shutdown", "freeze", "unresponsive",
]
```

**Key design decisions:**
- Both "representative" (median) and "extreme" (most negative) quotes
- Aspect-filtered: only show quotes where ABSA actually detected the target aspect
- Keyword search especially valuable for Nexus 6P narrative
- Explicit justification in notebook: "We use text evidence because Captum IG is deprioritized; aspect-level features are already semantic, so review quotes are a more faithful human-readable bridge."

---

## Step 4: Implement `src/explain/export.py`

**File:** `src/explain/export.py` (new)

```python
def build_product_result(
    product: str,
    events_df: pd.DataFrame,
    deltas_df: pd.DataFrame,
    recon_df: pd.DataFrame,
    quotes_df: pd.DataFrame,
    monthly_df: pd.DataFrame,
    aspects: list[str],
) -> dict:
    """
    Build structured analysis result for a single product.

    Returns: {
        parent_asin: str,
        product_name: str,
        n_events: int,
        events: [{
            event_month: str,
            detectors: [str],
            top_aspects: [{aspect, delta, direction, confidence, recon_contrib}],
            agreement: str,
            quotes: [{text, aspect, sentiment, stars, month}],
            narrative: str,
        }],
        timeline: [{month, aspects: {aspect: score}}],
        action_items: [{aspect, severity, direction, evidence_strength}],
    }
    """

def export_results(
    all_results: list[dict],
    output_dir: str = "results/explainability",
    dashboard_dir: str = "dashboard/data",
) -> None:
    """
    Save:
    - results/explainability/product_{asin}.json per product
    - results/explainability/summary.json (cross-product synthesis)
    - results/explainability/detection_events.parquet (all events)
    - results/explainability/aspect_deltas.parquet (all deltas)
    - dashboard/data/explainability.json (React app bundle)
    """
```

---

## Step 5: Notebook `04_explainability.ipynb` — 6-Act Structure

### Act 1: Setup & Data Loading (~5 cells)

```python
# Cell 1: Imports
import sys; sys.path.insert(0, "..")
from src.utils import DATA_PROCESSED, DATA_TIMESERIES, RESULTS_DIR, MODELS_DIR
from src.explain.aspect_delta import (
    compute_event_delta, rank_aspects, compute_all_events,
    bootstrap_delta_ci, random_window_null,
)
from src.explain.recon_decompose import (
    decompose_recon_error, compare_delta_recon, decompose_all_events,
)
from src.explain.review_evidence import select_quotes, keyword_evidence, NEXUS_6P_KEYWORDS
from src.explain.export import build_product_result, export_results
from src.drift.lstm_ae import LSTMAutoencoder, SentimentWindowDataset, score_anomalies
from src.drift.pelt import detect_pelt_product, fuse_events as pelt_fuse
from src.drift.cusum import detect_cusum_product, fuse_events as cusum_fuse

# Cell 2: Load data
monthly_df = pd.read_parquet(DATA_TIMESERIES / "aspect_sentiment_monthly.parquet")
reviews_df = pd.read_parquet(DATA_PROCESSED / "smartphone_reviews_clean.parquet")
absa_df = pd.read_parquet(DATA_PROCESSED / "review_aspect_sentiment.parquet")
case_asins = Path(DATA_PROCESSED / "case_study_asins.txt").read_text().strip().split("\n")
CONTROL_ASIN = "B01MPXRXR0"
ALL_ASINS = case_asins + [CONTROL_ASIN]
ASPECTS = [
    "audio", "battery", "build", "camera", "charging",
    "connectivity", "display", "performance", "software",
]

# Cell 3: Load LSTM-AE model
model = LSTMAutoencoder(input_dim=18, output_dim=9, hidden_dim=32, latent_dim=8)
model.load_state_dict(torch.load(MODELS_DIR / "drift/lstm_ae/best_lstm_ae.pt"))
model.eval()

# Cell 4: Re-run all 3 detectors on case study products
# (detection results not saved from notebook 03)
# For each product: run PELT, CUSUM, LSTM-AE scoring
# Fuse events, merge into unified events_df

# Cell 5: Save detection events
events_df.to_parquet(RESULTS_DIR / "explainability/detection_events.parquet")
```

### Act 2: Sanity Checks & Global Context (~4 cells)

Purpose: establish data quality BEFORE explaining anything.

1. **Missingness heatmap** — aspects x months for each case study product
2. **Review volume over time** — bar chart per product
3. **Global delta null distribution** — distribution of month-to-month deltas across ALL products
4. **Detection event summary table** — how many events per product per detector

### Act 3: Explainability Primitives — Validation (~4 cells)

Purpose: demonstrate and validate methods on a single well-understood event before scaling.

1. **Single event walkthrough on Nexus 6P** — compute delta, recon decomposition, quotes
2. **Methodology justification** — markdown cell explaining design decisions

### Act 4: Deep Case Studies — ALL 6 Products (~30 cells)

For EACH product, generate a standardized **6-panel analysis:**

**Panel 1: Annotated Timeline**
- 9 aspect sentiment lines + event markers from all 3 detectors
- Review volume as subplot

**Panel 2: Aspect Delta Ranking (per top event)**
- Horizontal bar chart colored by direction (red=deterioration, green=improvement)
- Coverage and confidence annotations

**Panel 3: LSTM-AE Reconstruction Error Decomposition**
- Per-aspect contribution % to anomaly score

**Panel 4: Delta-vs-Recon Agreement**
- Top-3 comparison table + agreement flag + interpretation

**Panel 5: Review Text Evidence**
- 4-6 representative quotes from drift window
- For Nexus 6P: keyword frequency table (pre vs post)

**Panel 6: Narrative & Action Items**
- What happened, primary driver, confidence, recommended action
- Industrial framing: what should the company do?

**Nexus 6P only (flagship rigor):**
- Bootstrap CI on top-3 aspect deltas
- Random-window null comparison
- Window sensitivity check (w=2,3,4)

**Control ASIN:**
- Demonstrate "no coherent story" — validates the system doesn't over-explain

### Act 5: Cross-Product Synthesis & Industrial Application (~6 cells)

1. **Aspect frequency table** — which aspects most often drive drift
2. **Detector complementarity matrix** — agreement/disagreement patterns
3. **Honest comparison story** — CUSUM vs LSTM-AE vs PELT positioning
4. **Industrial deployment recommendation:**
   - Hybrid monitoring (CUSUM primary + LSTM-AE early warning)
   - Monitoring cadence and escalation workflow
   - Alert prioritization formula
5. **Prioritized action items table** — all products

### Act 6: Limitations, Critical Reflection & Export (~4 cells)

1. Methodological limitations (sparsity, ABSA noise, selection bias, window sensitivity)
2. Why CUSUM beats LSTM-AE on this data (honest reflection)
3. Future work (Captum IG, domain models, streaming)
4. Export to JSON/parquet for React dashboard

---

## Key Files to Modify/Create

| File | Action | Purpose |
|------|--------|---------|
| `src/explain/aspect_delta.py` | **Rewrite** | Before/after delta ranking |
| `src/explain/recon_decompose.py` | **Create** | LSTM-AE per-aspect error decomposition |
| `src/explain/review_evidence.py` | **Create** | Review quote selection |
| `src/explain/export.py` | **Create** | JSON/parquet export for dashboard |
| `notebooks/04_explainability.ipynb` | **Rewrite** | Main notebook (replace placeholder) |
| `results/explainability/` | **Create dir** | Output directory for results |

**Existing files to reuse (DO NOT modify):**
- `src/drift/lstm_ae.py` — LSTMAutoencoder, SentimentWindowDataset, score_anomalies
- `src/drift/pelt.py` — detect_pelt_product, fuse_events
- `src/drift/cusum.py` — detect_cusum_product, fuse_events
- `src/data/aggregate.py` — normalization utilities
- `src/utils.py` — path constants
- `models/drift/lstm_ae/best_lstm_ae.pt` — trained model checkpoint

---

## Data Flow

```
Inputs:
  data/timeseries/aspect_sentiment_monthly.parquet  (Phase 2)
  data/processed/review_aspect_sentiment.parquet     (Phase 1)
  data/processed/smartphone_reviews_clean.parquet    (Phase 0)
  data/processed/case_study_asins.txt                (5 ASINs)
  models/drift/lstm_ae/best_lstm_ae.pt               (Phase 3)

Processing:
  1. Re-run 3 detectors on case study products -> events_df
  2. For each event: compute aspect deltas -> deltas_df
  3. For each LSTM-AE event: decompose recon error -> recon_df
  4. For each event: select review quotes -> quotes_df
  5. Build structured results per product
  6. Cross-product synthesis

Outputs:
  results/explainability/detection_events.parquet
  results/explainability/aspect_deltas.parquet
  results/explainability/recon_errors.parquet
  results/explainability/product_{ASIN}.json         (per product)
  results/explainability/summary.json                (cross-product)
  dashboard/data/explainability.json                 (React bundle)
  results/explainability/figures/                     (matplotlib PNGs)
```

---

## Visualization Specifications

### 1. Annotated Timeline (per product)
- Line plot: raw_mean_sentiment per aspect (9 lines) over year_month
- Vertical lines: CUSUM (blue dashed), LSTM-AE (red solid), PELT (green dotted)
- Review volume as bar chart in lower subplot

### 2. Aspect Delta Bar Chart (per event)
- Horizontal bars sorted by |delta|
- Red = deterioration, green = improvement
- Coverage score and confidence flag annotated

### 3. LSTM-AE Reconstruction Error Contribution (per event)
- Horizontal bars: contribution % per aspect
- Side-by-side with delta chart (2-panel figure)

### 4. Aspect Heatmap Over Time (per product)
- Heatmap: aspects x months, colored by raw_mean_sentiment (RdYlGn diverging)
- Grey cells for missing months, event markers overlaid

### 5. Cross-Product Summary
- Aspect frequency bar chart (top-1 driver across all events)
- Detector agreement diagram
- Priority action items table (pandas Styler)

---

## Verification Plan

1. **Unit tests for src/explain/ modules:**
   - aspect_delta: synthetic data with known delta, boundary edge cases
   - recon_decompose: contributions sum to 100%, masked aspects = 0
   - review_evidence: correct quote count, aspect filtering

2. **Notebook smoke test:**
   - Run on Nexus 6P only first
   - Check all 6 panels render
   - Verify JSON export is valid

3. **Sanity checks:**
   - Control product deltas should be small
   - Nexus 6P should surface battery/software as top aspects
   - LSTM-AE recon error should spike at known events

4. **Cross-validation:**
   - Window sensitivity (w=2,3,4) — consistent top aspects for Nexus 6P
   - Bootstrap CIs should not cross zero for confirmed events

---

## Implementation Order

| Step | What | Est. LOC | Dependencies |
|------|------|----------|--------------|
| 1 | `src/explain/aspect_delta.py` | ~120 | Phase 2 data |
| 2 | `src/explain/recon_decompose.py` | ~100 | LSTM-AE model |
| 3 | `src/explain/review_evidence.py` | ~100 | Phase 0+1 data |
| 4 | `src/explain/export.py` | ~80 | Steps 1-3 |
| 5 | Notebook Acts 1-2 (setup + sanity) | ~10 cells | Steps 1-4 |
| 6 | Notebook Act 3 (Nexus 6P validation) | ~5 cells | Step 5 |
| 7 | Notebook Act 4 (all 6 case studies) | ~30 cells | Step 6 |
| 8 | Notebook Act 5 (synthesis + industrial) | ~8 cells | Step 7 |
| 9 | Notebook Act 6 (limitations + export) | ~5 cells | Step 8 |

Steps 1-3 can be implemented in parallel (independent modules).
Step 4 depends on 1-3. Steps 5-9 are sequential.
