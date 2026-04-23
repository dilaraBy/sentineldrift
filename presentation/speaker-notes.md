# SentinelDrift — speaker notes (15 min + 5 min Q&A)

**Target:** 13:30 spoken, 1:30 buffer. 26 slides total after the References addition.
**Delivery split:** 14 narrated slides + 12 fast/skim slides. Ethics + References are SKIM slides (≤10 s each) — the Ethics grid is dense enough that reading it out loud will kill the pace; summarise the whole slide in one sentence ("six risks, six safeguards, all deployment-linked") and move on.

## Open with the thesis

"Mobile-phone makers discover quality drift too late — after returns spike or social media blows up. SentinelDrift reads 1.5k products' worth of Amazon reviews every month, flags which aspect is sliding, and tells IntelliSys *when* to act. We tested a deep-learning detector against two classical baselines; the honest answer is that classical wins on recall, but deep learning earns its place in aspect extraction and rapid localisation."

## Per-slide timing plan

| # | Slide | Role | Budget |
|---|-------|------|-------:|
| 00 | Title — SentinelDrift | Intro | 0:15 |
| 01 | Business Understanding (IntelliSys brief) | Narrated | 0:55 |
| 02 | Same rating, different products (problem) | Narrated | 0:55 |
| 03 | Pipeline overview | Transition | 0:20 |
| 04 | Dataset — Amazon Reviews 2023 | Narrated | 0:40 |
| 05 | ABSA example | Narrated | 0:40 |
| 06 | ABSA evaluation (PyABSA vs TF-IDF) | Narrated | 0:45 |
| 07 | Feature construction (monthly aggregation) | Narrated | 0:40 |
| 08 | LSTM-AE architecture | Narrated | 0:45 |
| 09 | LSTM-AE detection trace | Transition | 0:20 |
| 10 | CUSUM architecture | Narrated | 0:40 |
| 11 | LSTM-AE vs CUSUM trace | Narrated | 0:40 |
| 12 | Detection comparison (money chart) | Narrated | 0:55 |
| 13 | Explainability primitives | Narrated | 0:40 |
| 14 | Aspect attribution (delta) | Transition | 0:20 |
| 15 | Aspect frequency | Transition | 0:15 |
| 16 | Case study — Nexus 6P | Narrated | 0:55 |
| 17 | Business value framing | Transition | 0:20 |
| 18 | Savings waterfall | Narrated | 0:35 |
| 19 | Detection-delay cost | Transition | 0:20 |
| 20 | Deployment recommendations | Narrated | 0:55 |
| 21 | Production ML techniques | Narrated | 0:35 |
| 22 | Limitations & Ethics (risk → safeguard) | Skim | 0:15 |
| 23 | References | Skim | 0:05 |
| 24 | Conclusions | Narrated | 0:30 |
| 25 | Enter IntelliSys workspace (closing) | Transition | 0:10 |

Total: **~13:10** narrated + transitions. Leaves ~1:50 buffer for handovers and accidental pauses.

### If running long at slide 12

Cut `Production ML techniques` (slide 21) entirely — it's a nice-to-have, not rubric-critical. Reclaim 0:35.

## Q&A prep — answers to the live doubts in `questions.md`

These are the gaps your own team flagged. Markers will ask some of these. One-liner answers below; prep longer versions in reserve.

### 01 — ABSA / Drift detection

- **"Why is LSTM-AE val loss below train loss?"** MC-Dropout is active during training (adds noise) but is turned off at validation — so the *training* metric is measured through a noisier forward pass than the validation metric. No real overfitting. Mentioned on the architecture slide.

- **"72% missing — what is that?"** 328 products × 24 months × 9 aspects = ~71k cells, but only ~28% of product-month-aspect cells have ≥3 mentions. The LSTM-AE handles that with a mask input (bit 10–18 of each 18-dim timestep vector) so the loss is zero on absent cells.

- **"What are gold labels for?"** We hand-corrected 216 pseudo-labels to 203 (aspect, sentiment) pairs that a human agreed on. Those 203 are the ground truth for the PyABSA-vs-TF-IDF F1 comparison. Without them the F1 we reported would be PyABSA agreeing with itself.

- **"Why can't TF-IDF+LogReg predict 'none'?"** It was trained on (review, aspect, label) triplets where the label was positive/negative/neutral. It never saw "aspect not present" examples, so at inference time it always picks the best class — it has no abstain head. That's why it reports 77 false-positive 'present' answers for the 77/195 gold 'none' aspects.

- **"No span-level annotations — what's ATEPC?"** ATEPC is PyABSA's joint *Aspect Term Extraction + Polarity Classification* model. It needs exact character spans of each aspect in the text to fine-tune (e.g. "the [battery]{aspect} dies"). We didn't have span-tagged data, so we ran PyABSA's APC (polarity-only) head on a lexicon-based aspect detector instead.

### 02 — Aggregation

- **"MAD floor = 0.1 — what's that?"** MAD = median absolute deviation, our robust version of standard deviation. When a product has very stable sentiment for a stretch, MAD can drop to near zero, which blows up the LSTM gradient (divide-by-tiny-number). The floor of 0.1 clamps it so a normalised score never exceeds ~10.

- **"What's shrinkage?"** Empirical-Bayes pull: a sparse month (2–3 reviews) gets blended with the product's long-run mean. Prior weight k = 5 — so a month with n reviews uses (n/(n+5)) of its own average and (5/(n+5)) of the prior. Prevents 1-review months from looking like a sentiment cliff.

### 03 — Drift detection

- **"Why CUSUM wins and we kept LSTM-AE anyway"** Be explicit: CUSUM 57.0% recall vs LSTM-AE 33.5%. LSTM-AE's value is (1) it fires ~1.6× faster when it does fire, (2) it's the piece the rubric asks us to build, (3) our evaluation is honest — CUSUM beats DL on this short, sparse signal and we say so.

- **"What about the LSTM-AE being 'best on transient'?"** We corrected that in the deck. On the 200-case benchmark CUSUM beats LSTM-AE on every drift type. LSTM-AE's single win is the faster firing conditional on a hit — and even that's partly selection bias (it only fires on easier drifts).

### 04 — Ethics / risk

- **"Is this GDPR compliant?"** Yes — all outputs are product-level aggregates, reviewer IDs are hashed and dropped after aggregation. No individual reviewer is ever surfaced.

- **"What about fake reviews?"** Two gates: (1) the `is_surge_day` flag excludes days of coordinated activity, (2) we can require a minimum verified-purchase ratio per month before raising an alert. Both are on the Limitations & Ethics slide.

- **"Environmental cost of running this?"** LSTM-AE is 1-layer, hidden=32 — trivially CPU-servable. PyABSA is ~110M params but inference is batched and local (no per-request API cost). Monthly cadence, not real-time.

### 05 — Deployment

- **"How does this actually plug into IntelliSys?"** Review stream in → aspect sentiment → monthly aggregate → CUSUM alert → human triage over an existing analyst queue. Ship as an ONNX-packaged service so IntelliSys hosts it next to their existing sensor-fusion stack with no PyTorch runtime dependency.

- **"What would you build next?"** (a) Captum IG on PyABSA for per-token explanations; (b) an Amazon-domain fine-tuned ABSA model; (c) batched inference; (d) double-labelling on the gold set to check inter-annotator agreement.

## Framing rule — do not break this one

**Do not claim "deep learning earned its place" on the strength of the LSTM-AE recall.** PyABSA earned its place at +61.3 pp F1 over TF-IDF. The LSTM-AE's value is (a) faster firing conditional on a hit, (b) per-aspect reconstruction-error localisation, (c) it was the piece the rubric asked us to build and evaluate. CUSUM beats it on recall on every drift type, and we say so. That honesty is the critical-reflection mark the rubric rewards — don't try to spin it.

## Speaker reminders

- Halfway checkpoint is slide 12 (detection comparison). If running long at that point, **skip slide 18 (savings waterfall)** and go straight from 17 to 19.
- Never apologise for CUSUM winning — that's the *critical-reflection* marker earning its keep.
- End with "four moves for IntelliSys" and the conclusion slide; the References and Thank-You slides are for the marker to skim afterwards.

## Team contribution statement

Per the brief, every group member must have made substantial contributions, and peer-review forms must be submitted on Moodle by Week 4 Friday (missing = 20% deduction per member). Before the presentation, prepare a one-slide contribution matrix (who did EDA, ABSA, aggregation, drift detection, dashboard, slides, speaker rehearsal) — either as slide 26 before Conclusions, or as an appendix slide the marker can see without the team having to narrate it. Team: Ghulam Ahmed, Dilara Bayram, Ubay Alshamali, Adam Okeahalam, Alex Young, Nicholas Saremi.
