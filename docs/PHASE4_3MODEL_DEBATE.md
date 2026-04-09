# SentinelDrift Phase 4 — Three-Model Deliberation

**Generated:** 2026-04-09
**Models:** Claude Sonnet 4.6 (orchestrator) · GPT-5.4 via `codex-dl` (2 rounds) · Gemini 3.1 Pro via `gemini-analyst`
**Context read:** `src/explain/*.py` (4 modules), `Explainability.tsx`, `docs/PHASE4_IMPROVEMENT_PLAN.md`
**Protocol:** AIDL-WM9B7-DeepLearning/CLAUDE.md convergence protocol, 2 rounds

> **NOTE — GPT Round 1 branch discrepancy:** GPT-5.4 Round 1 read the `upbeat-euclid` worktree (wrong branch, has stub files). Its filesystem observations were incorrect; the full Phase 4 implementation is in `claude-dispatchv2`. GPT Round 2 was briefed on the actual implementations and updated its assessments accordingly. All findings below reflect the corrected Round 2 view.

---

## 1. Model Responses

### 1.1 Question A — Is the current implementation production-quality? What's missing?

**GPT-5.4 (R2):**
The implementation is functionally solid. The Python modules have correct logic for delta computation, bootstrap CIs, and reconstruction decomposition. The critical gap is *explanation validity*, not missing features. With 72% sparsity, any event-level explanation without review-count context, coverage scores, and sample sizes is fragile — a large delta on three mentions is not operational evidence. Second gap: missing explicit LSTM-AE failure analysis. The rubric rewards honesty; the system should show where the DL model fails (sparse aspects, gradual drift, cases where reconstruction error highlights a different aspect from the delta), because that disagreement is the critical reflection markers want to see. Third: all quotes are post-window only, so the narrative looks cherry-picked. Before/after quotes are more convincing for ambiguous low-volume events.

**Gemini 3.1 Pro:**
From an industrial operations perspective, critical missing elements are: (1) **Review volume/density overlay** — with 72% sparsity, a sentiment drop must visually encode the N-count; a drop based on 3 reviews must look different from one based on 300. (2) **Category/competitor baseline overlay** — if software sentiment drops across all 331 products simultaneously, it is a systemic OS update, not a product defect; cross-product average context is needed to isolate product-specific variance. (3) **Detection delay surfaced explicitly** — the LSTM-AE leads by 0.41 months on transients; ops teams need to see "detected 2 weeks early" as a concrete benefit. (4) **LLM-summarized themes** — TF-IDF keywords and raw quotes are cognitively heavy; an auto-generated one-sentence drift summary would make the dashboard actionable for non-technical users.

**Claude:**
The implementation is functionally complete for the assessment scope. The Python modules correctly implement the core techniques. The biggest production gap is the review volume overlay — the timeline shows sentiment trajectories with no indication of how many reviews support each data point, which is dishonest under 72% sparsity. The detection delay (0.41 months LSTM-AE lead) should appear somewhere visible in the dashboard — it is the main argument for why LSTM-AE has value despite lower recall, and it is currently buried in the notebook.

**Consensus:** All three models independently identified the review volume overlay and the LSTM-AE failure mode analysis as critical missing elements. Both are also the two additions most directly aligned with the assessment rubric's "critical reflection" criterion.

---

### 1.2 Question B — How should CUSUM and LSTM-AE be presented complementarily?

**GPT-5.4 (R2):**
The tiered UX (Confirmed/Early Warning/High Confidence) is correct in structure. One label improvement: "Confirmed" for CUSUM slightly overclaims certainty — "Statistical Alert" is more epistemically honest. However, this is a naming preference; the important change is making **detection delay explicit**. The 0.41-month lead is the primary argument for keeping the DL model in the system. It should appear per-event: "LSTM-AE detected this 2 weeks before CUSUM confirmed it." Also surface **alert burden**: how many events per product, how many require investigation. If CUSUM and LSTM-AE disagree on the top aspect driving an event, show that disagreement plainly — it is useful information, not an embarrassment.

**Gemini 3.1 Pro:**
The most academically impactful view is a **Dual-Signal Trajectory View**: plot LSTM-AE reconstruction error (a fast, derivative-like signal, sensitive to sudden manifold deviations) alongside CUSUM's cumulative sum statistic (a slow, integral-like signal, integrating persistent shifts) on a shared x-axis leading up to each event. For transient/fast drifts, the LSTM-AE error spikes violently above threshold 0.41 months early while CUSUM barely begins its slope. For slow/sustained drifts, LSTM-AE hovers just below threshold while CUSUM marches steadily to breach. Annotating these trajectories with "Fast Catch" and "Sustained Catch" directly visualises the mathematical difference between the algorithms and communicates their synergistic value without requiring the reader to understand the maths.

**Claude:**
The agreed tiered UX from the previous debate (solid blue Confirmed / dashed amber Early Warning / solid purple High Confidence) remains correct. The most important addition beyond that is making detection delay per-event visible. Gemini's Dual-Signal Trajectory View is architecturally excellent but complex to implement in 11 days; a simpler first step is a summary table in the event panel showing: detector(s) that fired, first-detection date per detector, delay between them, and LSTM-AE anomaly score at the event. That communicates complementarity without requiring a second chart type.

**Consensus:** All three models agree the detection delay must be surfaced and the tiered state system is correct. Gemini's Dual-Signal Trajectory View is the highest-impact full implementation; the detection-delay metadata table is a viable intermediate approach.

**Disagreement on "Confirmed" label:**
- GPT: rename to "Statistical Alert"
- Gemini, Claude: keep "Confirmed (CUSUM)" — clearer for evaluators

**Resolution:** Keep "Confirmed" for the demo. Add "(CUSUM)" parenthetical to make the basis explicit without jargon.

---

### 1.3 Question C — Are the P0 fixes correct? Additional issues?

**GPT-5.4 (R2):**
P0.1–P0.3 from the previous debate are all correct. **New P0 issue identified:** The recon chart in `Explainability.tsx` actively suppresses disagreement. `export.py:build_product_result` only exports the top-delta aspects into `event.top_aspects`; the TSX then filters those entries to the ones that have `recon_contrib` and preserves delta order. This means any aspect with high reconstruction contribution but modest delta is *completely invisible in the chart*. The practical effect is that the LSTM-AE visually appears more aligned with human-readable aspect rankings than it actually is — it hides the exact cases where the LSTM-AE is capturing something different from the before/after delta. This is a data integrity issue: the dashboard is not dishonest by omission — it is dishonest by active suppression of the most interesting disagreement cases.

**Gemini 3.1 Pro:**
The confidence threshold `obs_pre/obs_post >= 2` is mathematically weak — a sample of n=2 is insufficient to establish a reliable mean, particularly given high variance in Amazon reviews. This is not blocking for a demo but should be acknowledged as a limitation. The top-K overlap agreement metric is too crude — it ignores rank order within the top-K and relative distances between values. A Spearman rank correlation or Rank-Biased Overlap (RBO) metric would produce a defensible claim of "agreement" rather than a count-based approximation.

**Claude:**
The recon chart data suppression issue from GPT R2 is the most important new finding in this round. It should be elevated to P0.4. Additionally, `recon_decompose.py:decompose_recon_error` decomposes only the last timestep, but `score_anomalies()` in `lstm_ae.py` triggers on the max error across 3 timesteps. These must both be labeled correctly in the dashboard — the chart title should be "Reconstruction Error at Event Month" (not "LSTM-AE Error Decomposition") with a note: "Detector fires on max error over last 3 months; bars show the focal event month." This was already in P1.4 of the previous debate; it is now more urgent given the broader data integrity concern.

**New P0 from 3-model debate:**

| # | Issue | Area | Severity |
|---|-------|------|----------|
| P0.4 | Recon chart exports only top-delta aspects → suppresses high-recon/low-delta cases → LSTM-AE appears falsely aligned with delta ranking | Python + React | HIGH — data integrity |

---

### 1.4 Question D — Highest-impact P1/P2 improvements for the assessment

**GPT-5.4 (R2) ranking:**
1. Portfolio alert table — makes the project look like a real monitoring system
2. Recon chart data suppression fix (P0.4 above) — direct data integrity + correctness
3. CI bars on delta chart — statistical discipline, markers value uncertainty quantification
4. Pre-window quotes — reduces cherry-picking appearance
5. Mention-weighted delta option — addresses sparse-aspect volatility analytically
6. Rolling trend view — secondary once event-level explanation is sound
7. Event marker styling — polish, not substance

**Gemini 3.1 Pro ranking:**
1. connectNulls=false + volume bar chart — hides 72% sparsity, penalizes data integrity score if left in
2. Replace top-K overlap with Spearman rank correlation in `compare_delta_recon` — validates LSTM-AE explainability module mathematically
3. "Failure Modes" component — visualizing cases where LSTM-AE failed but CUSUM succeeded directly hits "critical reflection" rubric criterion

**Claude:**
1. P0.4 recon chart fix (export all aspects sorted by contribution_pct) — highest correctness impact, simultaneously fixes P1.1
2. Volume overlay on timeline — honest representation of the sparsity problem that defines this domain
3. LSTM-AE failure mode panel (disagree cases) — the academic rubric explicitly rewards this
4. Portfolio alert table — overall product completeness
5. Detection delay per-event display — makes the 0.41-month lead argument concrete

**Disagreements on ranking:**
- GPT elevates portfolio table highest; Gemini and Claude rank it below domain-specific improvements
- Gemini prioritizes Spearman upgrade; GPT and Claude consider it a P2 statistical nicety

---

## 2. Areas of Agreement (all 3 models)

| # | Finding | Confidence |
|---|---------|-----------|
| A1 | P0.1–P0.3 from previous debate confirmed correct | HIGH |
| A2 | Recon chart suppresses high-recon/low-delta aspects — data integrity issue | HIGH |
| A3 | Review volume overlay is essential with 72% sparsity | HIGH |
| A4 | Detection delay (0.41-month LSTM-AE lead) must be surfaced explicitly | HIGH |
| A5 | LSTM-AE failure mode analysis is the highest-value academic addition | HIGH |
| A6 | Tiered UX (Confirmed / Early Warning / High Confidence) is correct | HIGH |
| A7 | Last-timestep decomposition is a "faithfulness/framing bug," not a correctness bug — needs better labeling | HIGH |
| A8 | Pre-window quotes would strengthen the evidence narrative | MEDIUM |
| A9 | Top-K overlap agreement metric is weak; Spearman/RBO would be more rigorous | MEDIUM |
| A10 | Portfolio alert table is the most impactful overall UX addition | MEDIUM |

---

## 3. Disagreements and Resolutions

**D1: "Confirmed" vs "Statistical Alert" for CUSUM label**
- GPT: rename to "Statistical Alert" — avoids overclaiming certainty
- Gemini, Claude: keep "Confirmed (CUSUM)" — clearer for evaluators and ops users
- **Resolution:** Use "Confirmed (CUSUM)" with parenthetical. Both the simplicity and the accuracy concerns are satisfied.

**D2: Captum/token-level attribution absence**
- GPT R1: major gap, materially weakens the DL explainability claim
- GPT R2: legitimate deferral, not a major flaw as long as aspect-level attribution is strong
- Gemini: did not directly address
- Claude: agree with GPT R2 — the project plan explicitly defers Captum; aspect-level attribution + review evidence is sufficient for the assessment scope
- **Resolution:** Acknowledge Captum as future work in the dashboard's UI text and notebook narrative. No implementation required before April 20.

**D3: Top-K overlap vs Spearman upgrade**
- Gemini: replace with Spearman/RBO immediately — mathematically indefensible as "strong agreement"
- GPT: did not specifically address the metric; focused on the data suppression issue
- Claude: the metric is secondary to fixing the data suppression (P0.4). Once all aspects are exported, a Spearman upgrade is straightforward and high value.
- **Resolution:** Fix data suppression (P0.4) first. Add Spearman rank correlation to `compare_delta_recon` as P1.8 (small code change, high academic impact).

**D4: Portfolio table priority**
- GPT R2: highest impact overall
- Gemini: third priority (behind connectNulls + failure modes)
- Claude: fourth priority (correctness fixes first, then academic additions, then UX)
- **Resolution:** Priority ordering depends on scope. If grading considers the full dashboard: portfolio table is #1. If grading considers Phase 4 explainability only: recon fix and failure modes rank higher. Both must be done before April 20.

---

## 4. Refined Improvement Plan

### P0 — Must have (submission blockers)

| # | Improvement | Area | Effort | Source |
|---|-------------|------|--------|--------|
| P0.1 | Fix notebook callsites: `bootstrap_delta_ci`, `select_quotes` (add `scaffold_df`), `keyword_evidence` (treat return as list), `build_product_result`, `export_results` | Notebook | Small | 2-model + 3-model confirmed |
| P0.2 | Fix Recharts `<Cell>` bug — replace `<rect>` children with `<Cell fill={...} />` in aspect delta `<Bar>` | React | Small | 2-model + 3-model confirmed |
| P0.3 | Set `connectNulls={false}` on all 9 aspect `<Line>` components | React | Small | 2-model + 3-model confirmed |
| P0.4 | **NEW:** Fix recon chart data suppression — `export.py:build_product_result` currently only exports top-delta aspects; recon chart then filters these by `recon_contrib`. Fix: (a) export ALL observed aspects with `recon_error` and `contribution_pct` as a separate `recon_aspects` array sorted by `contribution_pct` desc; (b) update TSX recon chart to consume `recon_aspects` independently; (c) keep delta chart consuming `top_aspects` ordered by delta. This restores visibility of high-recon/low-delta disagreement cases. | Python + React | Medium | GPT R2 (new) |

### P1 — Should have (significant quality improvements)

| # | Improvement | Area | Effort | Source |
|---|-------------|------|--------|--------|
| P1.1 | Sort recon error chart by `contribution_pct` desc (this becomes automatic once P0.4 is implemented) | React | Small | 2-model → absorbed by P0.4 |
| P1.2 | Add `PortfolioAlertTable` component — status, top aspect, detector, confidence, date. If `Portfolio.tsx` is already a placeholder, integrate here rather than creating a new page. | React | Medium | 2-model + GPT R2 |
| P1.3 | Event marker distinction: CUSUM → solid blue; LSTM-AE only → dashed amber; both → solid purple. Remove uniform `strokeDasharray`. Add legend chip. | React | Small | 2-model + 3-model confirmed |
| P1.4 | Relabel recon chart: "Reconstruction Error at Event Month" with note: "Detector fires on max error over last 3 months; bars show the focal event month." | React | Trivial | 2-model + GPT R2 |
| P1.5 | Add review volume overlay on timeline — secondary bar chart (or area fill) showing review count per month, aligned to the sentiment LineChart | React | Medium | Gemini (new) + GPT R2 |
| P1.6 | Add detection delay display per event — in the event selector or event panel, show "LSTM-AE detected X.X months before CUSUM confirmed" when both fired | React + Python | Small | Gemini + GPT R2 (new) |
| P1.7 | Add "Detector Disagreement" panel — table/list of events where one detector fired and the other did not, with aspect delta and top aspect for context. Text note explaining *why* (sustained vs transient drift). | React | Medium | Gemini + Claude (new) |
| P1.8 | Upgrade `compare_delta_recon` to use Spearman rank correlation in addition to (or replacing) top-K overlap. Output: rho, p-value, top-K overlap. | Python | Small | Gemini (new) |
| P1.9 | Fix `select_quotes` per-aspect cap (computes `quotes_per_aspect` but exits on total count) | Python | Small | 2-model confirmed |
| P1.10 | Fix `keyword_evidence` `regex=False` | Python | Trivial | 2-model confirmed |
| P1.11 | Update test suite signatures | Tests | Small | 2-model confirmed |

### P2 — Nice to have (time permitting)

| # | Improvement | Area | Effort | Rationale |
|---|-------------|------|--------|-----------|
| P2.1 | CI bars on aspect delta chart (bootstrap data available) | React | Medium | Statistical discipline, uncertainty communication |
| P2.2 | `mode='detector_trigger'` in `decompose_recon_error` (decompose the argmax timestep over the 3-step scoring window, not just the last timestep) | Python | Medium | Honest attribution to what actually triggered LSTM-AE |
| P2.3 | Pre-window quotes in `select_quotes` for before/after comparison | Python | Small | Reduces cherry-picking narrative |
| P2.4 | Mention-weighted delta option in `compute_event_delta` | Python | Small | More robust under 72% sparsity |
| P2.5 | Dual-Signal Trajectory View: LSTM-AE recon error + CUSUM cumulative sum on shared x-axis before each event | React | Medium | Best visualization of detector complementarity |
| P2.6 | Sparsity vs. Recall scatter plot (static, for notebook/presentation) | Notebook | Small | Empirical evidence DL degrades faster under sparsity — direct academic hit |
| P2.7 | Rolling 3-month trend view | Python | Medium | Ongoing monitoring use case |
| P2.8 | E2E integration test: synthetic → events → explainability → JSON roundtrip | Tests | Medium | Submission robustness |
| P2.9 | `Sparse Data` badge when obs_pre < 2 or obs_post < 2 | React | Small | Uncertainty communication |
| P2.10 | Category baseline overlay (cross-product average sentinel per aspect) | Python + React | Large | Requires significant data pipeline work — only if time permits |

---

## 5. Revised CUSUM + LSTM-AE Complementary UX

### Confirmed elements (from 2-model debate, 3-model confirmed)

**Timeline markers:**
- CUSUM event → solid vertical line, blue `#3498db`, label "Confirmed (CUSUM)"
- LSTM-AE-only event → dashed vertical line, amber `#e67e22`, label "Early Warning (LSTM-AE)"
- Both detectors agree (within 2-month window) → solid vertical line, purple `#9b59b6`, label "High Confidence"

**Alert states (portfolio table):**
| State | Condition | Action |
|-------|-----------|--------|
| `High Confidence` | Both detectors + strong review support | Investigate immediately |
| `Confirmed` | CUSUM fired | Investigate |
| `Early Warning` | LSTM-AE only | Monitor 1–2 months |
| `Sparse Data` | Event detected, obs < 2 | Low confidence, monitor |
| `Historical` | Event > 6 months old, no current signal | Archive |

### New elements (from 3-model debate)

**Per-event detection delay display (P1.6):**
In the event drill-down header, show:
- Detectors: `CUSUM + LSTM-AE`
- First alert: `2016-08 (LSTM-AE)` → Confirmed: `2016-10 (CUSUM)`
- Lead time: `LSTM-AE led by 2 months`

**Detector Disagreement panel (P1.7):**
A table listing all 5 case study products with:
- N events detected by CUSUM only
- N events detected by LSTM-AE only
- N events detected by both (with average detection delay)
- Brief interpretation note per product

This panel is the academic "critical reflection" anchor — it makes the honest comparison visible rather than buried in the notebook.

**Dual-Signal Trajectory View (P2.5):**
For the Nexus 6P case study (most events, most data), plot:
- Top panel: LSTM-AE reconstruction error over time (spiky, derivative-like)
- Bottom panel: CUSUM cumulative sum statistic over time (smooth, integral-like)
- Shared x-axis; event markers aligned across both panels
- Annotate with "Fast Catch" at LSTM-AE spikes, "Sustained Catch" at CUSUM threshold crossings

---

## 6. New Statistical Concerns (Gemini, partially validated by Claude)

1. **Confidence threshold weakness:** `obs_pre >= 2 AND obs_post >= 2` for "high" confidence is statistically very weak (n=2 per side). For a production system this would need a minimum of n=5 and shrinkage. For the assessment, this should be acknowledged in a UI note: "Confidence ratings based on observation counts only; low-volume events should be treated with caution."

2. **Top-K overlap as agreement metric:** Classifying overlap ≥ 2/3 as "strong agreement" ignores rank order and relative magnitudes. A Spearman rank correlation between the full aspect delta ranking and the full reconstruction error ranking is mathematically rigorous and easy to compute. P1.8 above addresses this.

3. **raw_mean_sentiment for delta vs norm_score:** Using raw_mean_sentiment for delta (instead of norm_score) is correct for interpretability — the raw scale is human-readable ([-1, 1] sentiment labels). The norm_score is only needed for LSTM-AE input. No change required; this is a defensible design choice.

4. **Bootstrap resamples monthly means, not individual reviews:** `bootstrap_delta_ci` resamples individual reviews from the ABSA DataFrame — which is correct. The monthly delta in `aspect_delta.py` averages monthly means — which means under sparsity the monthly mean is computed from few observations. The bootstrap CIs will be wide when evidence is thin, which is exactly the desired behavior.

---

## 7. Implementation Sequence for April 20 (Revised)

Given 11 days remaining (April 9 → April 20):

**Days 1–2 (April 10–11): Pipeline integrity**
- P0.1: Fix all notebook callsites + re-run notebook
- P0.4: Fix recon chart data suppression in export.py (export `recon_aspects` separately, sorted by contribution_pct)
- P1.11: Fix test signatures at same time
- Verify: pytest tests/explain/ passes; notebook runs without errors

**Day 3 (April 12): Dashboard bug fixes**
- P0.2: `<Cell>` fix
- P0.3: `connectNulls={false}`
- P1.3: Event marker styling
- P1.4: Recon chart label + scoring note

**Days 4–5 (April 13–14): Volume overlay + recon chart**
- P1.5: Review volume overlay on timeline (review count per month as secondary bar)
- TSX update to consume `recon_aspects` from P0.4 fix

**Days 6–7 (April 15–16): Academic additions**
- P1.7: Detector Disagreement panel (case study summary)
- P1.6: Detection delay display per event
- P1.8: Spearman in compare_delta_recon

**Days 8–9 (April 17–18): Portfolio + Python polish**
- P1.2: Portfolio alert table
- P1.9, P1.10: Python minor fixes

**Days 10–11 (April 19–20): Verification and regeneration**
- Run full pipeline, regenerate dashboard bundle
- Update notebook narrative (failure modes section, honest LSTM-AE limitations)
- Final browser test of dashboard

---

## 8. Open Questions (carried forward from previous debate, updated)

1. **Scaffold DataFrame:** `select_quotes` requires `scaffold_df` (review_scaffold.parquet). Confirm this file is loadable in the notebook before fixing the callsite, or adjust the join logic.

2. **Portfolio.tsx state:** Is `dashboard/react/src/pages/Portfolio.tsx` still a placeholder with hardcoded rows in `claude-dispatchv2`? If so, P1.2 should be implemented there, not as a new component.

3. **LSTM model access at notebook runtime:** `decompose_recon_error` requires the trained LSTM-AE model weights. Confirm `models/drift/lstm_ae.pth` is available in the worktree before running the recon decomposition cells.

4. **Dashboard data bundle commit:** `dashboard/data/explainability.json` is gitignored. Confirm whether to commit a static version for the demo or regenerate from the notebook.

5. **Test runner:** Are tests run from the `claude-dispatchv2` branch or `alexs-branch`? The fix for P1.11 should land where the submission will be assembled from.

---

## 9. Convergence Status

| Question | Status | Confidence |
|----------|--------|-----------|
| A: Current implementation completeness | AGREED | HIGH — missing: volume overlay, failure mode panel |
| B: CUSUM + LSTM-AE complementary UX | AGREED | HIGH — tiered states + detection delay surface |
| C: P0 bug list | AGREED — P0.4 added | HIGH |
| D: P1/P2 priority ranking | MAJORITY — some ordering differences | MEDIUM |
| Statistical rigor of agreement metric | AGREED | MEDIUM — Spearman upgrade in P1.8 |
| Captum deferral | AGREED | HIGH — legitimate deferral, acknowledge in text |
| "Confirmed" label | MAJORITY (2/3) | MEDIUM — keep with "(CUSUM)" qualifier |
