# SentinelDrift Phase 4 — Production Improvement Plan

**Generated:** 2026-04-09
**Models consulted:** Claude Sonnet 4.6 (orchestrator) + GPT-5.4 via codex-dl (2 rounds)
**Gemini 3.1 Pro (gemini-analyst):** UNAVAILABLE — not loaded in this session (MCP server not initialised at session start). Two-model consensus applied.
**Debate topic:** "What should the SentinelDrift React dashboard show for a production industrial deployment?"
**Protocol:** AIDL-WM9B7-DeepLearning/CLAUDE.md convergence protocol, 2 rounds

---

## 1. Current Phase 4 State Assessment

### Implemented (solid)
| Module | Lines | Status | Notes |
|--------|-------|--------|-------|
| `src/explain/aspect_delta.py` | 404 | Complete | compute_event_delta, rank_aspects, compute_all_events, bootstrap_delta_ci, random_window_null |
| `src/explain/recon_decompose.py` | 286 | Complete | decompose_recon_error (LSTM-AE forward pass), compare_delta_recon, decompose_all_events |
| `src/explain/review_evidence.py` | 275 | Complete | select_quotes (TF-IDF dedup), keyword_evidence, NEXUS_6P_KEYWORDS |
| `src/explain/export.py` | 269 | Complete | build_product_result, export_results, dashboard JSON bundle |
| `dashboard/react/src/pages/Explainability.tsx` | 305 | Functional | Timeline + event drill-down + quotes + action items |
| `notebooks/04_explainability.ipynb` | 41 cells | Present | Written against older module signatures |

### Critical Gaps
1. **Notebook–module contract drift (P0):** The 41-cell notebook calls several functions with signatures that do not match the final module implementations. Specifically:
   - `bootstrap_delta_ci` called with incorrect arguments at cell ~125
   - `select_quotes` called without `scaffold_df` (required parameter) at cell ~144
   - `keyword_evidence` return type used as dict; function returns a list at cell ~172
   - `build_product_result` and `export_results` called with outdated argument patterns at cells ~144, ~271
   - **Impact:** The Phase 4 pipeline cannot be executed top-to-bottom without errors, which is a submission-reproducibility blocker.

2. **Recharts `<Cell>` bug (P0):** `Explainability.tsx:210` uses `<rect>` children inside `<Bar>` for per-bar colors. Recharts requires `<Cell>` from `recharts` to apply per-entry colors. The current code renders all bars the same color.

3. **`connectNulls=true` (P0):** `Explainability.tsx:147` sets `connectNulls={true}` on all 9 aspect lines. With 72% sparsity in the time series, this draws straight lines through missing months, visually inventing data continuity that does not exist.

4. **Recon chart ordering (P1):** `Explainability.tsx:227` shows the reconstruction error chart ordered by delta rank (top delta aspects), not by reconstruction contribution. This means the aspect with the highest LSTM-AE reconstruction error may not appear prominently.

5. **Missing portfolio view (P1):** The dashboard has no entry-point overview. Users must select a product before seeing any analysis. An industrial dashboard needs a triage table.

---

## 2. Multi-Model Deliberation Summary

### 2.1 Agreements — All Models Agree

| # | Finding | Confidence |
|---|---------|-----------|
| A1 | Fix notebook callsites before submission — P0 blocker | HIGH |
| A2 | Fix `<Cell>` bug for per-bar colors in aspect delta BarChart | HIGH |
| A3 | Set `connectNulls={false}` — 72% sparsity makes interpolation dishonest | HIGH |
| A4 | Sort recon error chart by `contribution_pct`, not by delta rank | HIGH |
| A5 | A portfolio alert table is the highest-value UX addition | HIGH |
| A6 | CUSUM + LSTM-AE should use a unified timeline with tiered visual markers | HIGH |
| A7 | Alert states: `Early Warning` (LSTM-AE only), `Confirmed` (CUSUM), `Historical` | HIGH |
| A8 | Relabel recon error chart from "LSTM-AE Error Decomposition" to "Reconstruction Error at Event Month" with an explanatory note | HIGH |
| A9 | `build_product_result` should export separate `delta_aspects` and `recon_aspects` arrays | MEDIUM |
| A10 | `select_quotes` computes `quotes_per_aspect` but never uses it — fix or remove | MEDIUM |

### 2.2 Disagreements Resolved

**Disagreement 1: LSTM-AE last-timestep attribution vs. detector trigger alignment**

- **Claude (Round 1):** Using the last timestep is defensible for interpretability — it answers "which aspect was most anomalous at the event month?" The detection scoring rule (max across 3 timesteps) is a different concern.
- **Codex (Round 1):** This is a correctness problem — the dashboard implies it explains *why the alert fired*, but the alert may have been triggered by `t-2` or `t-1`.
- **Round 2 resolution:** Both positions are defensible depending on framing. If relabeled explicitly as "Reconstruction Error at Event Month," the last-timestep view is acceptable for a demo. If the label claims to explain the alert trigger, it needs to decompose the same scoring window (`max` across 3 timesteps).
- **Decision taken:** Keep last-timestep decomposition. Relabel chart explicitly (A8 above). Add optional `mode='detector_trigger'` to `decompose_recon_error` as a P2 enhancement. This avoids the harder refactor before April 20.

**Disagreement 2: Notebook contract drift — P0 or P1?**

- **Claude (Round 1):** P1 — fixable in a few hours, not a conceptual failure.
- **Codex (Round 1-2):** P0 for submission reproducibility — "if the submitted branch cannot rerun the Phase 4 notebook and regenerate the dashboard bundle, that is a serious credibility problem."
- **Decision taken:** Classified as **P0**. The notebook must run cleanly top-to-bottom against the final module signatures before April 20.

**Disagreement 3: Alert UX — timeline markers vs. inbox vs. both**

- **Claude:** Unified timeline with tiered markers (solid line = CUSUM, dashed = LSTM-AE only).
- **Codex:** Unified alert lifecycle with plain-language badges (`Early warning`, `Confirmed`).
- **Decision taken:** Both are compatible and complementary. **Implement both:** tiered timeline markers on the product page AND a portfolio alert table as the entry point. Use the Codex-suggested state names: `Early Warning`, `Confirmed`, `Historical`.

---

## 3. Production Dashboard Requirements

For an operations team at a consumer electronics company monitoring product quality via Amazon reviews, the dashboard must support **triage** as its primary workflow.

### Essential (P0/P1)

1. **Portfolio alert table (entry point):** Grid of all case study products with columns: product name, current status (Normal / Watch / Confirmed), top degrading aspect, detector that fired, confidence (High/Medium/Low based on review support + detector agreement), date first seen. Sortable by status and severity.

2. **Product timeline view:** Full aspect sentiment trajectory with event markers. CUSUM events: solid vertical line (blue). LSTM-AE-only events: dashed vertical line (red). Both detectors in same window: double marker with amber background. Marker legend must be visible.

3. **Event drill-down panel:** For each selected event: aspect delta chart (red/green bars), reconstruction error at event month (by contribution%), agreement label, review count supporting the evidence.

4. **Review evidence panel:** Pre-window AND post-window quotes for comparison (currently only post-window). Keyword frequency table (pre vs. post count + ratio) for products with curated keywords.

5. **Action items:** Aspect, severity, direction, evidence strength, evidence support (number of reviews in post-window for that aspect).

### Should Have (P1/P2)

6. **Confidence/uncertainty display:** CI bars on aspect delta chart when bootstrap data is available. Null percentile: "This delta is in the top X% of random windows."

7. **Data quality indicators:** Coverage score per aspect, sparsity warning when obs_pre or obs_post < min_obs, `Sparse data` status badge.

8. **Alert state management (simplified for demo):** Acknowledge button, `Historical` vs. active distinction.

9. **Date range filter:** Allow filtering the timeline to a specific date range.

### Not Required for April 20

- Peer/product-family comparison views
- Release/firmware overlay
- API endpoints (static JSON is sufficient for the submission)
- Full alert ownership/ticketing system

---

## 4. CUSUM + LSTM-AE Complementary UX Design

**Agreed pattern: Unified timeline + alert inbox with tiers**

### On the timeline (product page)
- CUSUM event → **solid vertical line, blue (#3498db)**, labeled "Confirmed"
- LSTM-AE-only event → **dashed vertical line, amber (#e67e22)**, labeled "Watch"
- Both detectors agree (within same 2-month window) → **solid vertical line, purple (#9b59b6)**, labeled "High Confidence"

### Alert states (portfolio table + event selector)
| State | Condition | Recommended action |
|-------|-----------|-------------------|
| `Confirmed` | CUSUM fired | Investigate immediately |
| `Early Warning` | LSTM-AE only, no CUSUM yet | Monitor for 1-2 months |
| `Historical` | Event >6 months old, no current signal | Archive |
| `Sparse Data` | Event detected but obs_pre or obs_post < 2 | Low confidence, monitor |

### Plain-language confidence for non-technical ops users
- Confidence: "High (both detectors + strong review support)" / "Medium (one detector)" / "Low (sparse data)"
- Support: "Based on 142 reviews"
- Agreement: "LSTM-AE detected this 0.4 months before CUSUM confirmed it"

### Alert fatigue prevention
- CUSUM opens a `Confirmed` alert (actionable now)
- LSTM-AE-only opens an `Early Warning` (monitor, not yet actionable by default)
- Portfolio table defaults to showing only `Confirmed` alerts; `Early Warning` is a secondary tab
- Consecutive LSTM-AE anomaly months are collapsed into one watch item in the alert summary

---

## 5. Prioritised Improvement List

### P0 — Must Have (blocks submission credibility)

| # | Improvement | Area | Effort | Files |
|---|-------------|------|--------|-------|
| P0.1 | Fix notebook callsites: `bootstrap_delta_ci`, `select_quotes` (add `scaffold_df`), `keyword_evidence` (treat as list), `build_product_result`, `export_results` | Notebook | Small | `notebooks/04_explainability.ipynb` |
| P0.2 | Fix Recharts `<Cell>` bug — replace `<rect>` children with `<Cell fill={...} />` in aspect delta `<Bar>` | React | Small | `Explainability.tsx:210` |
| P0.3 | Set `connectNulls={false}` on all 9 aspect `<Line>` components | React | Small | `Explainability.tsx:147` |

### P1 — Should Have (significant quality improvement)

| # | Improvement | Area | Effort | Files |
|---|-------------|------|--------|-------|
| P1.1 | Sort recon error chart by `contribution_pct` descending (not by delta rank); update `build_product_result` to export `recon_aspects` as a separate field ordered by recon contribution | React + Python | Small | `Explainability.tsx:227`, `export.py:89` |
| P1.2 | Add `PortfolioAlertTable` component — portfolio entry point with status, top aspect, detector, confidence, date | React | Medium | New component in `src/pages/` or `src/components/` |
| P1.3 | Update event marker styling: solid line (CUSUM), dashed (LSTM-AE only), double/purple (both); add legend chip below timeline | React | Small | `Explainability.tsx:153-162` |
| P1.4 | Add relabeling for recon chart: "Reconstruction Error at Event Month" with note "LSTM-AE alerts may be triggered by any of the last 3 months; bars show the focal event month." | React | Trivial | `Explainability.tsx:224` |
| P1.5 | Fix `select_quotes` to use `quotes_per_aspect` cap (line 130 computes it but line 166 exits on total, not per-aspect) | Python | Small | `review_evidence.py:130, 166` |
| P1.6 | Fix `keyword_evidence` to use `regex=False` in `.str.contains()` for safety | Python | Trivial | `review_evidence.py:249, 250` |
| P1.7 | Update test suite to match final module signatures (same signature drift as notebook) | Tests | Small | `tests/explain/test_aspect_delta.py`, `test_review_evidence.py` |

### P2 — Nice to Have (time permitting)

| # | Improvement | Area | Effort | Rationale |
|---|-------------|------|--------|-----------|
| P2.1 | Add CI bars to aspect delta chart (when bootstrap data available) | React | Medium | Shows uncertainty to reviewers |
| P2.2 | Add `mode='detector_trigger'` to `decompose_recon_error` (decompose max-of-3-timestep window used by score_anomalies) | Python | Medium | Honest attribution to LSTM-AE trigger |
| P2.3 | Add pre-window quotes to `select_quotes` for before/after comparison | Python | Small | Better narrative |
| P2.4 | Add mention-weighted option to `compute_event_delta` (currently averages monthly means equally under sparsity) | Python | Small | More robust under 72% sparsity |
| P2.5 | Add `sentiment_trend.py`: rolling 3-month trend for "what's happening right now" (event-free view) | Python | Medium | Current monitoring use case |
| P2.6 | Add end-to-end integration test: synthetic data → events → explainability → JSON roundtrip | Tests | Medium | Submission robustness |
| P2.7 | Data freshness indicator in dashboard header | React | Trivial | Ops context |
| P2.8 | Add `Sparse Data` status badge for events with obs_pre < 2 or obs_post < 2 | React | Small | Uncertainty communication |

---

## 6. Implementation Sequence for April 20 Deadline

Given 11 days remaining (April 9 → April 20), recommended order:

**Days 1-2 (April 10-11): Fix the pipeline**
- P0.1: Fix all notebook callsites — run notebook top-to-bottom, fix each error as it appears
- P1.7: Fix test signatures at the same time (same issue, same fix)
- Verify: `pytest tests/explain/` passes; notebook runs without errors

**Day 3 (April 12): Dashboard bug fixes**
- P0.2: `<Cell>` fix
- P0.3: `connectNulls={false}`
- P1.3: Event marker styling (CUSUM solid / LSTM-AE dashed)
- P1.4: Relabel recon chart

**Days 4-5 (April 13-14): Recon chart + portfolio table**
- P1.1: Fix recon chart ordering (update export.py + Explainability.tsx)
- P1.2: `PortfolioAlertTable` component — this is the biggest UX upgrade

**Days 6-7 (April 15-16): Python module polish**
- P1.5: `quotes_per_aspect` cap fix
- P1.6: `regex=False` in keyword_evidence
- P2.3: Pre-window quotes (if time allows)

**Days 8-11 (April 17-20): Final verification and write-up**
- Run full pipeline, regenerate dashboard bundle
- Update notebook narrative (case studies, false-positive example, cross-product stats)
- Final review of dashboard in browser

---

## 7. Open Questions for Alex

1. **Scaffold DataFrame:** `select_quotes` requires a `scaffold_df` parameter (review_scaffold.parquet with review_pk). Does the current notebook load this file, or should the function signature change to derive the join key differently?

2. **Portfolio table scope:** The improvement plan recommends a portfolio alert table. Should this be a new page (`/alerts`) with a nav link, or a summary panel added to the top of the existing `/explainability` page?

3. **Test runner access:** The test suite (`tests/explain/`) may have the same signature drift as the notebook. Should the test fixes be done on `claude-dispatchv2` or committed directly to `alexs-branch` after merging?

4. **LSTM model access:** `decompose_recon_error` requires the trained LSTM-AE model. Is `models/drift/lstm_ae.pth` (or similar) available in the repo for the notebook to load? If not, the recon decomposition cells will fail at runtime.

5. **Dashboard data bundle:** `dashboard/data/explainability.json` is gitignored. Should the notebook regenerate this file as part of the submission, or should a static version be committed for the demo?

---

## 8. Gemini Availability Note

The `gemini-analyst` MCP server (Gemini 3.1 Pro) was configured in `.mcp.json` but was not loaded at session start — the server was not present in the session's deferred tool registry. This means:
- All findings above are from a 2-model consensus (Claude + GPT 5.4 via codex-dl)
- Items marked HIGH confidence have 2/2 model agreement
- A follow-up Gemini review is recommended when the server is available (particularly on Q2 production requirements and Q3 UX patterns, where Gemini's architectural perspective would be most valuable)
- No findings were discarded due to single-model sourcing; all items were independently validated by both models
