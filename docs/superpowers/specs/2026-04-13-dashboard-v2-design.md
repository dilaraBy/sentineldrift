# SentinelDrift Dashboard v2 — Design Spec

> Agreed 2026-04-13 via 3-model deliberation (Claude Opus 4.6 + GPT 5.4 + Gemini 3.1 Pro)

---

## 1. Overview

SentinelDrift's dashboard serves two audiences in one app:

1. **Academic markers** — via a full-screen tutorial overlay that acts as the 15-minute presentation
2. **Industry stakeholders** — via an enterprise-style PM workspace underneath

The tutorial auto-plays on every page load (this IS the presentation tool). A "Skip to Dashboard" button lets the presenter bypass it after showing it once. A "Presentation Mode" button in the header re-triggers it on demand.

### Key Decisions (3-model consensus)

- **PELT removed** from all operational views. Mentioned once in tutorial slide 4 as "evaluated and retired" (22.5% recall).
- **LSTM-AE + CUSUM** presented as complementary ensemble, not competitors.
- **Star Rating baseline** shown only in tutorial as the "why star ratings aren't enough" motivator.
- **No fake enterprise integrations** (Jira, Slack buttons) — a marker will ask "does this work?" and it doesn't.
- **No opaque fused risk scores** — rule-based alert states that can be explained in one sentence.
- **No fabricated business metrics** (RMA risk, revenue impact) — we have no real data to back these up.

---

## 2. Architecture

### Dual-Layer System

```
┌──────────────────────────────────────────┐
│         Tutorial Overlay (Layer 1)       │
│   Full-screen, 6 slides, auto-plays     │
│   on every load. Framer Motion driven.   │
│   Back / Next / Skip to Dashboard        │
├──────────────────────────────────────────┤
│         Industry Dashboard (Layer 2)     │
│   4-page PM workspace. Top nav.          │
│   Visible after tutorial dismissed.      │
└──────────────────────────────────────────┘
```

### Tech Stack (unchanged)

- React 18 + TypeScript + Vite
- Tailwind CSS (custom "Ink & Signal" theme — paper backgrounds, editorial typography)
- Recharts for all data visualization
- Framer Motion for tutorial transitions and page animations
- Static JSON data in `public/data/` — no backend required

### State Management

- `showTutorial` boolean in App-level state, initialized to `true` on every mount
- "Skip to Dashboard" sets it to `false`
- "Presentation Mode" header button sets it back to `true`
- `tutorialSlide` index (0-5) for navigation within the tutorial
- All other state remains page-local (product selection, event selection, aspect toggles)

---

## 3. Tutorial Overlay (Layer 1)

Full-screen overlay with dark semi-transparent backdrop. Content centered in a max-width container. Framer Motion `AnimatePresence` for slide transitions (slide-left/slide-right based on navigation direction).

### Slide Definitions

| # | Title | Question It Answers | Content | Visual |
|---|-------|--------------------| --------|--------|
| 0 | The Problem | Why can't we just use star ratings? | "A 3.8-star phone could have excellent hardware and terrible software. Star ratings caught only 2.5% of drift events in our benchmark." | Two mock product cards with identical ratings but opposite aspect sentiment profiles. Use Gemini-generated comparison visual. |
| 1 | Aspect Extraction | How do we understand what users feel about each dimension? | PyABSA (FAST-LSA-T-V2) extracts sentiment for 9 aspects. Macro F1 = 0.883 vs TF-IDF baseline 0.314 (+51.5pp). Zero-shot, no fine-tuning needed. Evaluated on 203 human-corrected triplets, 5-fold CV. | Annotated review example showing highlighted aspects + the big F1 comparison bar. |
| 2 | Temporal Signals | How do individual reviews become a trackable signal? | Monthly aggregation with shrinkage smoothing (sparse months pulled toward global mean) and MAD normalization. 328 products with 24+ months of data. | Animated line chart: raw noisy points → smoothed time series. Show before/after. |
| 3 | Dual-Detector System | How do we detect when sentiment shifts? | "One detector isn't enough." LSTM-AE = rapid anomaly detector (0.41 month delay, best on transient drift). CUSUM = persistent degradation monitor (62.5% recall, best overall). PELT evaluated and retired (22.5% recall). Together: comprehensive early warning. | Recall/delay scatter or bar chart. PELT shown greyed-out. Diagram showing Watch → Alert → Critical pipeline. |
| 4 | Explainability | What drove each drift event? | Aspect delta ranking identifies which dimensions shifted. LSTM-AE reconstruction error decomposition shows what the autoencoder thinks broke. Review evidence grounds every finding in real customer language. | Nexus 6P case study: aspect delta bars + 2-3 real review quotes. |
| 5 | Enter the Dashboard | (CTA) | "Now see it in action." Large button: "Enter IntelliSys Workspace". | Fade/scale transition into the Command Center page, pre-loaded with Nexus 6P data. |

### Tutorial Navigation

- **Bottom bar:** Back (disabled on slide 0) | Slide dots (clickable) | Next / "Enter Dashboard" (on last slide)
- **Top-right:** "Skip to Dashboard" link (always visible, small, non-intrusive)
- **Keyboard:** Left/Right arrows, Escape to skip
- **No auto-advance** — presenter controls the pace

### Tutorial Visual Style

- Dark backdrop (ink-300 at 95% opacity) with centered content card (paper-50 background)
- Card max-width: 900px, generous padding
- Same Instrument Serif / Manrope / JetBrains Mono typography as main dashboard
- Slide transitions: horizontal slide + fade, 400ms, ease-out
- Stats/numbers animate in with count-up effect when slide becomes active
- Charts animate with Recharts' built-in `isAnimationActive`

---

## 4. Industry Dashboard (Layer 2)

### Navigation

Top navigation bar (same "Ink & Signal" style as current). Logo + pulsing red dot on left. 4 page links. "Presentation Mode" button on right.

```
● SentinelDrift    Command Center | Product Pulse | Root Cause | System Health    [▶ Presentation]
```

### Page 1: Command Center

**Purpose:** "What needs attention right now?" — the PM's daily starting point.

**Sections:**

1. **Alert Summary Strip**
   - 4 stat cards: Critical count, Alert count, Watch count, Normal count
   - Animated count-up on page load

2. **Triage Queue**
   - Sorted by severity: Critical → Alert → Watch
   - Each row shows:
     - Product name
     - Alert state badge (color-coded pill: deep-red/red/amber)
     - Alert type label: "Persistent" (CUSUM) or "Transient" (LSTM-AE) or "Confirmed" (both)
     - Top worsening aspect (colored pill)
     - Severity value (aspect delta magnitude)
     - Detection month
     - Lead time (if LSTM-AE fired before CUSUM: "LSTM-AE warned X months early")
     - Review volume support (number of reviews in the drift window)
   - Clicking a row navigates to Product Pulse for that product

3. **Portfolio Health**
   - 5 case study product cards (compact)
   - Each shows: product name, RAG dot, active alert count, top issue aspect
   - RAG logic:
     - Green: no alerts in last 6 months
     - Amber: Watch-level alerts only
     - Red: Alert or Critical level active

4. **Data Context**
   - "Monitoring 328 products across 312,100 reviews (Amazon 2015-2020)"
   - Last data point indicator

### Page 2: Product Pulse

**Purpose:** "What's happening with this specific product over time?"

**Sections:**

1. **Product Selector** — pill buttons (same design as current Signals page)

2. **Aspect Sentiment Timeline**
   - 9-aspect line chart (same as current)
   - Unified drift markers replacing the old per-detector colors:
     - Dashed amber vertical line = Watch (LSTM-AE only)
     - Solid teal vertical line = Alert (CUSUM only)
     - Solid deep-red vertical line = Critical (both)
   - Tooltip on marker hover: detector name, top aspect, delta value

3. **Aspect Toggle Pills** — same as current, filter which lines are visible

4. **Event Timeline**
   - Chronological cards below the chart
   - Each card: month, alert state badge, type label, top aspect + delta, review count
   - Clicking a card navigates to Root Cause for that event

### Page 3: Root Cause

**Purpose:** "What drove this specific drift event?"

**Sections:**

1. **Product + Event Selectors** (same as current Attribution page)

2. **Event Context Header**
   - Alert state badge, detection month, detector(s) that fired
   - Lead time (if applicable)
   - Review volume in window

3. **Two-Column Analysis** (same layout as current)
   - Left: Aspect Sentiment Delta (horizontal bars, red = deterioration, green = improvement)
   - Right: LSTM-AE Reconstruction Error Decomposition (horizontal bars, aspect-colored)
   - Below: Detector agreement indicator

4. **Review Evidence** (same as current)
   - 2x2 grid of review cards with aspect pills, star ratings, sentiment scores

5. **Recommended Action** (new)
   - Deterministic mapping based on top worsening aspect:
     - battery → "Escalate to Battery QA — review recent hardware revision changes"
     - software → "Flag for Software Engineering — check recent OTA/firmware updates"
     - connectivity → "Escalate to RF Engineering — review baseband firmware"
     - display → "Flag for Display QA — check panel supplier changes"
     - build → "Escalate to Manufacturing QA — review assembly line reports"
     - camera → "Flag for Camera Team — check ISP firmware and lens QC"
     - audio → "Flag for Audio Engineering — review speaker/mic component supplier"
     - charging → "Escalate to Power Systems — check charging IC and cable compatibility"
     - performance → "Flag for Performance Engineering — review thermal throttling and memory management"
   - Each recommendation shows: aspect, severity, direction, suggested owner, suggested action
   - Disclaimer: "Recommendations are rule-based heuristics. Human review required before action."

### Page 4: System Health

**Purpose:** "How reliable is this system?" — gives academic evaluation metrics a permanent home.

**Sections:**

1. **Detector Performance**
   - Table: CUSUM vs LSTM-AE (recall, mean delay, events/product)
   - By-drift-type grouped bar chart (step, gradual, transient, multi_aspect)
   - Note: "PELT (22.5% recall) and Star Rating baseline (2.5%) were evaluated and excluded from the production system."

2. **LSTM-AE Architecture**
   - Architecture diagram (same as current Detection page)
   - Training details table

3. **ABSA Validation**
   - PyABSA vs TF-IDF F1 comparison
   - Per-aspect F1 grouped bar chart
   - Evaluation methodology note (203 gold triplets, 5-fold CV)

4. **Pipeline Overview**
   - 4-step pipeline visualization (same as current Overview page)
   - Data contract summary

5. **Caveats & Limitations**
   - Sparse months: shrinkage smoothing mitigates but doesn't eliminate
   - Amazon demographic bias: US-skewed, verified/unverified mix
   - Weakly supervised attribution: no ground-truth aspect labels
   - Human-in-the-loop required: all detections need manual review
   - Historical data only: system monitors past reviews, not real-time stream

---

## 5. Alert State Logic

Rule-based fusion of LSTM-AE and CUSUM detections. Fully deterministic, fully explainable.

```
For each product, for each month:

  lstm_fired = LSTM-AE flagged this month as anomalous
  cusum_fired = CUSUM detected a changepoint at this month

  if lstm_fired AND cusum_fired (within ±1 month window):
    state = CRITICAL
    type = "Confirmed by both detectors"
    color = deep-red (#991B1B)

  else if cusum_fired:
    state = ALERT
    type = "Persistent degradation (CUSUM)"
    color = signal-red (#D4483B)

  else if lstm_fired:
    state = WATCH
    type = "Transient anomaly (LSTM-AE)"
    color = signal-amber (#C4880D)

  else:
    state = NORMAL
    color = signal-teal (#2D7D6F)
```

**Lead time calculation:** For CRITICAL events, lead_time = cusum_month - lstm_month. If positive, LSTM-AE warned first.

---

## 6. Data Requirements

### New JSON: `public/data/alerts.json`

Pre-computed from existing explainability.json by classifying each event using the alert state logic above. Structure:

```json
{
  "alerts": [
    {
      "parent_asin": "B019BX7F86",
      "product_name": "Google Nexus 6P",
      "event_month": "2016-01",
      "state": "WATCH",
      "type": "Transient anomaly (LSTM-AE)",
      "detector": "LSTM-AE",
      "top_aspect": "connectivity",
      "top_delta": -0.904,
      "direction": "deterioration",
      "review_count": 47,
      "lead_time": null
    }
  ],
  "portfolio": [
    {
      "parent_asin": "B019BX7F86",
      "product_name": "Google Nexus 6P",
      "health": "red",
      "active_alerts": 14,
      "top_issue": "build"
    }
  ]
}
```

### Existing JSON (kept, PELT events filtered out at render time)

- `public/data/explainability.json` — timeline data, aspect deltas, review quotes
- `public/data/drift_metrics.json` — detector comparison stats (for System Health page)
- `public/data/absa_metrics.json` — ABSA evaluation stats (for System Health page)

---

## 7. Visual Design

Retain the "Ink & Signal" editorial aesthetic from v1:

- Paper background (#FAFAF7), warm borders (#E8E5DF)
- Instrument Serif headings, Manrope body, JetBrains Mono data
- Grain texture overlay
- Framer Motion page transitions and staggered reveals

### New Visual Elements

- **Alert state badges:** Colored pills with icon (Watch = amber outline, Alert = red fill, Critical = deep-red fill + pulse animation)
- **Lead time callout:** Small inline badge showing "LSTM-AE warned X months early" where applicable
- **Review volume indicator:** Small bar or number next to each event showing review count in window
- **Tutorial slide transitions:** Horizontal slide + fade, slide dots navigation
- **Recommended action cards:** Aspect-colored left accent (NOT left border — use a small colored square or dot), suggested owner in bold, action in regular weight

### Gemini-Generated Visuals

Use Gemini's image generation for:
- Tutorial slide 0: comparison visual showing two phones with identical star ratings but different aspect profiles
- Tutorial slide 3: conceptual diagram of Watch → Alert → Critical pipeline
- Any other tutorial visuals that benefit from custom illustration

---

## 8. File Structure

```
dashboard/react/src/
  App.tsx                       — Route setup + tutorial state management
  components/
    Tutorial.tsx                — Full-screen overlay, 6 slides
    TutorialSlide.tsx           — Individual slide wrapper with animations
    AlertBadge.tsx              — Reusable Watch/Alert/Critical badge
    StatCard.tsx                — Animated stat display
    AspectPill.tsx              — Colored aspect label
  pages/
    CommandCenter.tsx            — Triage queue + portfolio health
    ProductPulse.tsx             — Per-product timeline + events
    RootCause.tsx                — Aspect attribution + review evidence
    SystemHealth.tsx             — Academic evaluation metrics
  hooks/
    useCountUp.ts               — Number animation (existing)
    useAlerts.ts                — Load + classify alerts from explainability data
  public/data/
    explainability.json          — Existing
    drift_metrics.json           — Existing
    absa_metrics.json            — Existing
    alerts.json                  — New, pre-computed alert classifications
```

---

## 9. Defensibility Matrix

Every feature maps to either an academic requirement or an industry use case:

| Feature | Academic Justification | Industry Justification |
|---------|----------------------|----------------------|
| Tutorial overlay | IS the 15-minute presentation | Onboarding for new users |
| ABSA comparison (tutorial) | LO4: evaluate DL vs ML baseline | Validates the extraction pipeline |
| Dual-detector ensemble | LO4: DL model evaluation | Comprehensive coverage beats single-method |
| Alert state badges | Shows DL + statistical fusion | PM needs severity at a glance |
| Triage queue | Demonstrates operational viability | Core PM workflow |
| Aspect timeline | Visualizes temporal aggregation pipeline | Monitor product quality dimensions |
| Reconstruction error decomposition | Showcases DL model internals | Automated root cause triage |
| Review evidence | Grounds weakly-supervised attribution | Real customer voice behind every alert |
| Recommended actions | Shows system produces actionable output | Reduces PM decision time |
| System Health page | Houses all evaluation metrics | Transparency into model reliability |
| Lead time display | Justifies keeping LSTM-AE despite lower recall | Early warning saves response time |
| Caveats section | Critical reflection markers want to see | Honest about system limitations |
