import { useState, useEffect, useCallback } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { useSlideTimeline } from '../hooks/useSlideTimeline'

interface Props { onDismiss: () => void }

const TOTAL_SLIDES = 21

/* ── colour map (mirrors tailwind.config) ─────────────────────────── */
const AC: Record<string, string> = {
  battery: '#C47D5C', camera: '#B5728A', display: '#A89070',
  software: '#5B86AB', build: '#8B7FB5', performance: '#6B8CA3',
  connectivity: '#C4A94D', audio: '#7C9EB2', charging: '#8BAA6E',
}
const SIG = { red: '#D4483B', teal: '#2D7D6F' }
const DET = { cusum: '#6A7B8B', lstm: '#4A8C7F' }
const INK = { dim: '#9C9C94', med: '#6B6B63', deep: '#3D3D37', black: '#1B1B18' }
const PAP = { cream: '#F0ECE5', bone: '#E8E5DF', stone: '#D4D0C8' }

/* ── mock data ────────────────────────────────────────────────────── */
const PROFILES = {
  A: [
    { a: 'battery', s: 0.82 }, { a: 'camera', s: 0.75 }, { a: 'display', s: 0.88 },
    { a: 'software', s: -0.45 }, { a: 'build', s: 0.71 }, { a: 'performance', s: -0.32 },
  ],
  B: [
    { a: 'battery', s: -0.61 }, { a: 'camera', s: 0.22 }, { a: 'display', s: 0.35 },
    { a: 'software', s: 0.79 }, { a: 'build', s: -0.48 }, { a: 'performance', s: 0.85 },
  ],
}

const NOISE = [.12,-.08,.15,-.03,.1,-.14,.07,-.11,.05,-.09,.13,-.06,.08,-.12,.04,-.1,.11,-.07,.06,-.13,.09,-.05,.14,-.08]
const TIMELINE = (() => {
  const raw: number[] = [], smooth: number[] = []
  for (let i = 0; i < 24; i++) {
    const base = 0.6 - (i > 14 ? (i - 14) * 0.06 : 0)
    raw.push(base + Math.sin(i * 0.7) * 0.15 + NOISE[i])
    smooth.push(base + Math.sin(i * 0.7) * 0.05)
  }
  return { raw, smooth }
})()

const CUSUM_OBS = [.62,.58,.63,.57,.61,.59,.60,.56,.62,.58,.52,.47,.43,.39,.36,.32,.29,.26,.24,.22]
const CUSUM_VALS = (() => {
  const vals: number[] = []; let s = 0
  for (const v of CUSUM_OBS) { s = Math.max(0, s + (0.6 - v) - 0.02); vals.push(s) }
  return vals
})()
const CUSUM_THRESH = 0.5

const LSTM_OBS = [.62,.59,.63,.58,.61,.60,.58,.56,.62,.55,.48,.35,.28,.24,.38,.52,.57,.60,.59,.61]
const LSTM_RECON = [.15,.18,.12,.21,.16,.19,.14,.22,.17,.38,.72,1.45,2.41,2.78,1.85,.52,.24,.18,.15,.14]
const LSTM_THRESH = 1.997

const DETECTORS = [
  { m: 'CUSUM', r: 0.625, d: 0.952, c: DET.cusum, active: true },
  { m: 'LSTM-AE', r: 0.46, d: 0.413, c: DET.lstm, active: true },
  { m: 'PELT', r: 0.225, d: 0.489, c: PAP.stone, active: false },
  { m: 'Star Rating', r: 0.025, d: 0.6, c: PAP.stone, active: false },
]

const DELTAS = [
  { a: 'connectivity', d: -0.90 }, { a: 'battery', d: -0.57 },
  { a: 'audio', d: -0.48 }, { a: 'performance', d: -0.37 }, { a: 'display', d: -0.26 },
]

/* ── new slide data ──────────────────────────────────────────────── */
const FUNNEL = [
  { label: 'Total Products', value: '1,501', bar: 1.0 },
  { label: 'Dense (12+ months)', value: '331', bar: 0.22 },
  { label: 'Significant Drift', value: '102', bar: 0.068 },
  { label: 'Case Studies', value: '5', bar: 0.003 },
]

const ABSA_EVAL = [
  { a: 'battery',      dl: 0.91, ml: 0.38 },
  { a: 'camera',       dl: 0.89, ml: 0.35 },
  { a: 'display',      dl: 0.92, ml: 0.29 },
  { a: 'software',     dl: 0.85, ml: 0.31 },
  { a: 'build',        dl: 0.87, ml: 0.28 },
  { a: 'performance',  dl: 0.90, ml: 0.34 },
  { a: 'connectivity', dl: 0.86, ml: 0.26 },
  { a: 'audio',        dl: 0.88, ml: 0.30 },
  { a: 'charging',     dl: 0.84, ml: 0.32 },
]

/* Nexus 6P (B019BX7F86) — battery aspect: real monthly data Jan 2016–Dec 2017, normalized (rating-1)/4.
   Healthy through Sep 2016, early decay Nov-Dec 2016, cliff May 2017, rock bottom Sep 2017. */
const NEXUS6P_BATTERY = [
  0.83, 0.85, 0.81, 0.70, 0.76, 0.71, 0.78, 0.71,
  0.76, 0.71, 0.61, 0.49, 0.62, 0.43, 0.46, 0.43,
  0.17, 0.10, 0.11, 0.07, 0.02, 0.13, 0.06, 0.08,
]

/* Nexus 6P — build/hardware aspect: real monthly data Jan 2016–Dec 2017.
   Holds longer than battery, then catastrophic cliff Apr 2017 when bootloop recognised as systemic design flaw. */
const NEXUS6P_BUILD = [
  0.75, 0.90, 0.76, 0.76, 0.66, 0.65, 0.71, 0.70,
  0.68, 0.56, 0.53, 0.52, 0.73, 0.61, 0.57, 0.16,
  0.13, 0.08, 0.14, 0.03, 0.08, 0.04, 0.15, 0.08,
]

/* ── framer slide variants ────────────────────────────────────────── */
const slideVariants = {
  enter: (d: number) => ({ x: d > 0 ? 200 : -200, opacity: 0 }),
  center: { x: 0, opacity: 1 },
  exit: (d: number) => ({ x: d < 0 ? 200 : -200, opacity: 0 }),
}

/* ── SVG helpers ──────────────────────────────────────────────────── */
function dataPath(data: number[], x0: number, x1: number, y0: number, y1: number, vMin: number, vMax: number): string {
  return data.map((v, i) => {
    const x = x0 + (i / (data.length - 1)) * (x1 - x0)
    const y = y0 + (1 - (v - vMin) / (vMax - vMin)) * (y1 - y0)
    return `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`
  }).join(' ')
}

/* ── shared layout pieces ─────────────────────────────────────────── */
function SlideLabel({ num, label }: { num: string; label: string }) {
  return (
    <div className="gs-label flex items-center gap-3 mb-4">
      <span className="font-mono text-xs text-signal-red font-semibold">{num}</span>
      <span className="font-mono text-xs uppercase tracking-[0.2em] text-ink-50">{label}</span>
    </div>
  )
}

function StatLine({ children, className }: { children: React.ReactNode; className?: string }) {
  return (
    <div className={`gs-stat flex items-baseline gap-3 mt-auto pt-4 border-t border-paper-300 ${className ?? ''}`}>
      {children}
    </div>
  )
}

/* ════════════════════════════════════════════════════════════════════
   SLIDE 0 — The Problem
   ════════════════════════════════════════════════════════════════════ */
function Slide0() {
  const containerRef = useSlideTimeline((tl, _el) => {
    tl.from('.gs-label', { autoAlpha: 0, x: -10, duration: 0.3 }, 0.1)
      .from('.gs-heading', { autoAlpha: 0, y: 24, duration: 0.5 }, 0.15)
      .from('.gs-caption', { autoAlpha: 0, y: 16, duration: 0.4 }, 0.3)
      .from('.gs-card', { autoAlpha: 0, y: 20, stagger: 0.12, duration: 0.5 }, 0.4)
      .from('.gs-rating', { autoAlpha: 0, scale: 0.8, stagger: 0.1, duration: 0.4 }, 0.6)
      .from('.gs-bar', { scaleX: 0, stagger: 0.04, duration: 0.5 }, 0.9)
      .from('.gs-stat', { autoAlpha: 0, y: 10, duration: 0.3 }, '>-0.2')
  })

  const renderBars = (data: typeof PROFILES.A) => (
    <div className="space-y-2 mt-3">
      {data.map(({ a, s }) => (
        <div key={a} className="flex items-center gap-3">
          <span className="text-sm text-ink-100 w-24 capitalize">{a}</span>
          <div className="flex-1 flex items-center h-3 bg-paper-200 rounded-full relative">
            <div className="absolute inset-y-0 left-1/2 w-px bg-paper-400" />
            <div
              className="gs-bar h-full rounded-full absolute"
              style={{
                backgroundColor: s > 0 ? SIG.teal : SIG.red,
                left: s > 0 ? '50%' : `${50 + s * 50}%`,
                width: `${Math.abs(s) * 50}%`,
                transformOrigin: s > 0 ? 'left' : 'right',
              }}
            />
          </div>
          <span className={`font-mono text-sm w-12 text-right ${s > 0 ? 'text-signal-teal' : 'text-signal-red'}`}>
            {s > 0 ? '+' : ''}{s.toFixed(2)}
          </span>
        </div>
      ))}
    </div>
  )

  return (
    <div ref={containerRef} className="flex-1 flex flex-col min-h-0">
      <SlideLabel num="03" label="The Problem" />
      <h2 className="gs-heading font-display text-4xl md:text-5xl leading-tight mb-3">
        Same rating. <span className="italic text-ink-100">Different products.</span>
      </h2>
      <p className="gs-caption text-lg text-ink-100 leading-relaxed mb-6">
        Star ratings caught only 2.5% of drift events. Aspect-level analysis is essential.
      </p>

      <div className="grid grid-cols-2 gap-6 flex-1 min-h-0">
        {(['A', 'B'] as const).map(key => (
          <div key={key} className="gs-card p-5 rounded-xl bg-paper-100 border border-paper-300">
            <div className="flex items-baseline justify-between mb-1">
              <span className="text-base font-medium text-ink-200">Phone {key}</span>
              <span className="gs-rating font-mono text-2xl text-ink-300">3.8 ★</span>
            </div>
            <p className="text-sm text-ink-50 mb-2">
              {key === 'A' ? 'Great hardware, broken software' : 'Great software, degraded hardware'}
            </p>
            {renderBars(PROFILES[key])}
          </div>
        ))}
      </div>

      <div className="flex items-baseline justify-center gap-6 mt-auto pt-4 border-t border-paper-300">
        <div className="flex items-baseline gap-3">
          <span className="font-mono text-3xl font-semibold text-signal-red">2.5%</span>
          <span className="text-base text-ink-50">with star ratings alone</span>
        </div>
        <svg className="text-ink-30" width="28" height="16" viewBox="0 0 28 16" fill="none" xmlns="http://www.w3.org/2000/svg">
          <path d="M1 8h24M19 1l6 7-6 7" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"/>
        </svg>
        <div className="flex items-baseline gap-3">
          <span className="font-mono text-3xl font-semibold text-signal-teal">62.5%</span>
          <span className="text-base text-ink-50">with aspect-level analysis</span>
        </div>
      </div>
    </div>
  )
}

/* ════════════════════════════════════════════════════════════════════
   SLIDE 1 — ABSA
   ════════════════════════════════════════════════════════════════════ */
function Slide1() {
  const TOKENS = [
    { word: 'battery', aspect: 'battery', score: -0.92 },
    { word: 'camera', aspect: 'camera', score: 0.85 },
    { word: 'Software', aspect: 'software', score: -0.78 },
  ]

  const containerRef = useSlideTimeline((tl, _el) => {
    tl.from('.gs-label', { autoAlpha: 0, x: -10, duration: 0.3 }, 0.1)
      .from('.gs-heading', { autoAlpha: 0, y: 24, duration: 0.5 }, 0.15)
      .from('.gs-caption', { autoAlpha: 0, y: 16, duration: 0.4 }, 0.3)
      .from('.gs-review', { autoAlpha: 0, y: 16, duration: 0.5 }, 0.5)
      .from('.gs-highlight', { backgroundColor: 'rgba(0,0,0,0)', stagger: 0.25, duration: 0.4 }, 0.9)
      .from('.gs-pill', { autoAlpha: 0, y: 12, stagger: 0.2, duration: 0.35 }, 1.2)
      .from('.gs-pick', { autoAlpha: 0, y: 12, duration: 0.4 }, '>+0.1')
  })

  return (
    <div ref={containerRef} className="flex-1 flex flex-col min-h-0">
      <div>
        <SlideLabel num="04" label="ABSA" />
        <h2 className="gs-heading font-display text-4xl md:text-5xl leading-tight mb-3">
          One review, <span className="italic text-ink-100">nine dimensions</span>
        </h2>
      </div>
      <p className="gs-caption text-lg text-ink-100 leading-relaxed mb-6">
        PyABSA extracts aspect-level sentiment from raw text. No fine-tuning needed.
      </p>

      <div className="gs-review flex-1 min-h-0 overflow-hidden bg-paper-100 border border-paper-300 rounded-xl p-5 flex flex-col justify-center">
        <p className="text-lg md:text-xl text-ink-200 leading-relaxed mb-4">
          &ldquo;The{' '}
          <span className="gs-highlight px-1.5 py-0.5 rounded-md" style={{ backgroundColor: `${AC.battery}30` }}>
            <span style={{ color: AC.battery }} className="font-medium">battery</span>
          </span>{' '}
          dies after 2 hours, but the{' '}
          <span className="gs-highlight px-1.5 py-0.5 rounded-md" style={{ backgroundColor: `${AC.camera}30` }}>
            <span style={{ color: AC.camera }} className="font-medium">camera</span>
          </span>{' '}
          is still excellent.{' '}
          <span className="gs-highlight px-1.5 py-0.5 rounded-md" style={{ backgroundColor: `${AC.software}30` }}>
            <span style={{ color: AC.software }} className="font-medium">Software</span>
          </span>{' '}
          update made everything slower.&rdquo;
        </p>

        <div className="flex flex-wrap gap-4 justify-center">
          {TOKENS.map(t => (
            <div key={t.aspect} className="gs-pill flex items-center gap-2 bg-white px-4 py-2 rounded-full border border-paper-300">
              <span className="w-3 h-3 rounded-full" style={{ backgroundColor: AC[t.aspect] }} />
              <span className="text-base font-medium capitalize text-ink-200">{t.aspect}</span>
              <span className={`font-mono text-base font-semibold ${t.score > 0 ? 'text-signal-teal' : 'text-signal-red'}`}>
                {t.score > 0 ? '+' : ''}{t.score.toFixed(2)}
              </span>
            </div>
          ))}
        </div>

        {/* Sentiment scale */}
        <div className="mt-5 flex flex-col items-center gap-1">
          <div className="flex items-center gap-2 w-64">
            <span className="font-mono text-[10px] text-signal-red">-1.0</span>
            <div className="flex-1 h-1.5 rounded-full" style={{
              background: `linear-gradient(to right, ${SIG.red}, ${PAP.bone} 50%, ${SIG.teal})`,
            }} />
            <span className="font-mono text-[10px] text-signal-teal">+1.0</span>
          </div>
          <span className="text-[10px] text-ink-50 tracking-wide">Negative &larr; Sentiment &rarr; Positive</span>
        </div>

      </div>

      {/* ── Before / After comparison ── */}
      <div className="gs-pick mt-3">
        <div className="grid grid-cols-2 gap-4 max-w-lg mx-auto">
            <div className="bg-paper-200 border border-paper-300 rounded-lg p-4 text-center">
              <span className="text-[10px] font-mono text-ink-50 uppercase tracking-wider block mb-2">Traditional</span>
              <span className="text-2xl tracking-wide">&#9733;&#9733;&#9733;&#9734;&#9734;</span>
              <p className="text-sm text-ink-100 mt-1 font-medium">&ldquo;Mixed feelings&rdquo;</p>
              <p className="text-[11px] text-ink-50 mt-2 italic">One number hides three stories.</p>
            </div>
            <div className="bg-paper-100 border border-paper-300 rounded-lg p-4" style={{ borderColor: `${SIG.teal}40` }}>
              <span className="text-[10px] font-mono text-signal-teal uppercase tracking-wider block mb-2 text-center">Aspect-Based</span>
              <div className="space-y-1.5">
                {TOKENS.map(t => (
                  <div key={t.aspect} className="flex items-center justify-between">
                    <div className="flex items-center gap-2">
                      <span className="w-2 h-2 rounded-full" style={{ backgroundColor: AC[t.aspect] }} />
                      <span className="text-sm capitalize text-ink-200">{t.aspect}</span>
                    </div>
                    <span className={`font-mono text-sm font-semibold ${t.score > 0 ? 'text-signal-teal' : 'text-signal-red'}`}>
                      {t.score > 0 ? '+' : ''}{t.score.toFixed(2)}
                    </span>
                  </div>
                ))}
              </div>
              <p className="text-[11px] text-ink-50 mt-2 italic text-center">Actionable. Aspect by aspect.</p>
            </div>
        </div>
      </div>

    </div>
  )
}

/* ════════════════════════════════════════════════════════════════════
   SLIDE 2 — Feature Construction
   ════════════════════════════════════════════════════════════════════ */
function Slide2() {
  const W = 560, H = 180
  const X0 = 50, X1 = 540, Y0 = 15, Y1 = 155
  const vMin = -0.1, vMax = 1.0

  const rawPath = dataPath(TIMELINE.raw, X0, X1, Y0, Y1, vMin, vMax)
  const smoothPath = dataPath(TIMELINE.smooth, X0, X1, Y0, Y1, vMin, vMax)
  const rawDots = TIMELINE.raw.map((v, i) => ({
    cx: X0 + (i / 23) * (X1 - X0),
    cy: Y0 + (1 - (v - vMin) / (vMax - vMin)) * (Y1 - Y0),
  }))

  const containerRef = useSlideTimeline((tl, el) => {
    tl.from('.gs-label', { autoAlpha: 0, x: -10, duration: 0.3 }, 0.1)
      .from('.gs-heading', { autoAlpha: 0, y: 24, duration: 0.5 }, 0.15)
      .from('.gs-caption', { autoAlpha: 0, y: 16, duration: 0.4 }, 0.3)
      .from('.gs-chart', { autoAlpha: 0, y: 16, duration: 0.4 }, 0.45)
      .from('.gs-dot', { autoAlpha: 0, scale: 0, stagger: 0.03, duration: 0.25 }, 0.6)

    // Draw the smoothed line
    const line = el.querySelector('.gs-smooth-line') as SVGPathElement | null
    if (line) {
      const len = line.getTotalLength()
      tl.fromTo('.gs-smooth-line',
        { strokeDasharray: len, strokeDashoffset: len },
        { strokeDashoffset: 0, duration: 1.5, ease: 'power2.inOut' },
        1.0,
      )
    }

    tl.from('.gs-stats-overlay', { autoAlpha: 0, y: -8, duration: 0.4 }, '>-0.3')
  })

  return (
    <div ref={containerRef} className="flex-1 flex flex-col min-h-0">
      <SlideLabel num="06" label="Feature Construction" />
      <h2 className="gs-heading font-display text-4xl md:text-5xl leading-tight mb-3">
        From reviews to <span className="italic text-ink-100">time series</span>
      </h2>
      <p className="gs-caption text-lg text-ink-100 leading-relaxed mb-5">
        Monthly aggregation with shrinkage smoothing and MAD normalization.
      </p>

      <div className="gs-chart relative flex-1 bg-paper-100 border border-paper-300 rounded-xl p-4 overflow-hidden">
        <div className="gs-stats-overlay absolute top-3 right-3 text-right text-xs text-ink-50 leading-relaxed">
          <div><span className="font-mono font-semibold text-ink-300">328</span> products &middot; <span className="font-mono font-semibold text-ink-300">24+</span> months</div>
          <div><span className="font-mono font-semibold text-ink-300">6&times;18</span> window &middot; shrinkage + MAD</div>
        </div>
        <div className="flex gap-4 mb-2 text-xs text-ink-50">
          <span className="flex items-center gap-2"><span className="w-4 h-px inline-block" style={{ backgroundColor: PAP.stone }} /> Raw</span>
          <span className="flex items-center gap-2"><span className="w-4 h-0.5 inline-block rounded" style={{ backgroundColor: SIG.teal }} /> Smoothed</span>
        </div>
        <svg viewBox={`0 0 ${W} ${H}`} width="100%" className="overflow-visible">
          {/* Grid lines */}
          {[0, 0.25, 0.5, 0.75, 1.0].map(v => {
            const y = Y0 + (1 - (v - vMin) / (vMax - vMin)) * (Y1 - Y0)
            return <line key={v} x1={X0} x2={X1} y1={y} y2={y} stroke={PAP.bone} strokeDasharray="3 3" />
          })}
          {/* Y-axis labels */}
          {[0, 0.5, 1.0].map(v => {
            const y = Y0 + (1 - (v - vMin) / (vMax - vMin)) * (Y1 - Y0)
            return <text key={v} x={X0 - 8} y={y + 3} textAnchor="end" fontSize="9" fill={INK.dim} fontFamily="JetBrains Mono">{v.toFixed(1)}</text>
          })}
          {/* X-axis labels */}
          {[0, 6, 12, 18, 23].map(i => (
            <text key={i} x={X0 + (i / 23) * (X1 - X0)} y={Y1 + 14} textAnchor="middle" fontSize="8" fill={INK.dim} fontFamily="JetBrains Mono">
              {`${2015 + Math.floor(i / 12)}-${String((i % 12) + 1).padStart(2, '0')}`}
            </text>
          ))}
          {/* Raw dots */}
          {rawDots.map((d, i) => (
            <circle key={i} className="gs-dot" cx={d.cx} cy={d.cy} r={2.5} fill={PAP.stone} />
          ))}
          {/* Raw path (faint) */}
          <path d={rawPath} fill="none" stroke={PAP.stone} strokeWidth={1} opacity={0.5} />
          {/* Smoothed line (GSAP draws this) */}
          <path className="gs-smooth-line" d={smoothPath} fill="none" stroke={SIG.teal} strokeWidth={2.5} strokeLinecap="round" />
        </svg>
      </div>

    </div>
  )
}

/* ════════════════════════════════════════════════════════════════════
   SLIDE 3 — LSTM-AE Architecture
   ════════════════════════════════════════════════════════════════════ */
function Slide3() {
  const CY = 100
  const nodeData = [
    { cx: 60,  w: 100, h: 90, label: 'Input',          sub: '6 × 18',      fill: PAP.cream,       stroke: PAP.bone,        sw: 1.5 },
    { cx: 210, w: 120, h: 66, label: 'Encoder LSTM',   sub: 'hidden = 32', fill: `${SIG.teal}0A`, stroke: `${SIG.teal}28`, sw: 1.5 },
    { cx: 370, w: 90,  h: 42, label: 'Latent Space',    sub: 'dim = 8',     fill: `${SIG.teal}18`, stroke: SIG.teal,        sw: 2 },
    { cx: 530, w: 120, h: 66, label: 'Decoder LSTM',   sub: 'hidden = 32', fill: `${SIG.teal}0A`, stroke: `${SIG.teal}28`, sw: 1.5 },
    { cx: 680, w: 130, h: 90, label: 'Reconstruction',  sub: '6 × 18',     fill: PAP.cream,       stroke: PAP.bone,        sw: 1.5 },
  ]

  /* Tapered flow polygons between adjacent nodes */
  const flows = nodeData.slice(0, -1).map((from, i) => {
    const to = nodeData[i + 1]
    const x1 = from.cx + from.w / 2, x2 = to.cx - to.w / 2
    const ft = CY - from.h / 2, fb = CY + from.h / 2
    const tt = CY - to.h / 2,   tb = CY + to.h / 2
    return `${x1},${ft} ${x2},${tt} ${x2},${tb} ${x1},${fb}`
  })

  const containerRef = useSlideTimeline((tl, _el) => {
    tl.from('.gs-label', { autoAlpha: 0, x: -10, duration: 0.3 }, 0.1)
      .from('.gs-heading', { autoAlpha: 0, y: 24, duration: 0.5 }, 0.15)
      .from('.gs-caption', { autoAlpha: 0, y: 16, duration: 0.4 }, 0.3)
      .from('.gs-arch', { autoAlpha: 0, y: 16, duration: 0.4 }, 0.45)
      // Flow connectors taper in
      .from('.gs-flow', { autoAlpha: 0, stagger: 0.08, duration: 0.3 }, 0.55)
      // Nodes scale from their own centres
      .from('.gs-node', { autoAlpha: 0, scale: 0.85, transformOrigin: 'center center', stagger: 0.1, duration: 0.45 }, 0.6)
      // Dimension annotations
      .from('.gs-dim', { autoAlpha: 0, y: 5, stagger: 0.05, duration: 0.25 }, 1.1)
      // Equation reveal
      .from('.gs-error', { autoAlpha: 0, y: 12, duration: 0.4 }, 1.3)
      .from('.gs-stat', { autoAlpha: 0, y: 10, duration: 0.3 }, '>-0.1')
  })

  return (
    <div ref={containerRef} className="flex-1 flex flex-col min-h-0">
      <SlideLabel num="07" label="LSTM-Autoencoder" />
      <h2 className="gs-heading font-display text-4xl md:text-5xl leading-tight mb-3">
        Learn normal. <span className="italic text-ink-100">Detect anomaly.</span>
      </h2>
      <p className="gs-caption text-lg text-ink-100 leading-relaxed mb-5">
        Trained on drift-free products only. High reconstruction error signals drift.
      </p>

      <div className="gs-arch flex-1 bg-paper-100 border border-paper-300 rounded-xl p-6 flex flex-col justify-center overflow-hidden">
        <svg viewBox="0 0 740 200" width="100%" className="overflow-visible">
          {/* Flow connectors — tapered trapezoids showing dimensional compression */}
          {flows.map((pts, i) => (
            <polygon key={i} className="gs-flow" points={pts}
              fill={`${SIG.teal}06`} stroke={`${SIG.teal}10`} strokeWidth={0.5}
            />
          ))}
          {/* Architecture nodes — heights proportional to dimensionality */}
          {nodeData.map((n, i) => (
            <g key={i} className="gs-node" transform={`translate(${n.cx}, ${CY})`}>
              <rect x={-n.w / 2} y={-n.h / 2} width={n.w} height={n.h} rx={i === 2 ? 6 : 8}
                fill={n.fill} stroke={n.stroke} strokeWidth={n.sw}
              />
              <text x={0} y={i === 2 ? -2 : -6} textAnchor="middle"
                fontSize={i === 2 ? '13' : '14'} fontWeight="500" fill={INK.black}
              >{n.label}</text>
              <text x={0} y={i === 2 ? 14 : 12} textAnchor="middle"
                fontSize="11" fontFamily="JetBrains Mono" fill={INK.dim}
              >{n.sub}</text>
            </g>
          ))}
          {/* Dimensionality annotations — show the compression ratio */}
          {[
            { x: 60,  y: CY - 51, t: '108', c: INK.dim,  fw: '400' },
            { x: 210, y: CY - 39, t: '32',  c: INK.dim,  fw: '400' },
            { x: 370, y: CY - 24, t: '8',   c: SIG.teal, fw: '600' },
            { x: 530, y: CY - 39, t: '32',  c: INK.dim,  fw: '400' },
            { x: 680, y: CY - 51, t: '108', c: INK.dim,  fw: '400' },
          ].map((d, i) => (
            <text key={i} className="gs-dim" x={d.x} y={d.y} textAnchor="middle"
              fontSize="10" fontFamily="JetBrains Mono" fill={d.c} fontWeight={d.fw}
              opacity={d.fw === '600' ? 1 : 0.55}
            >{d.t}</text>
          ))}
        </svg>

        {/* Anomaly equation — editorial flanking-rule treatment */}
        <div className="gs-error mt-4">
          <div className="flex items-center gap-3 justify-center">
            <div className="h-px w-14 bg-paper-300" />
            <p className="font-mono text-[15px] text-ink-200 tracking-wide">
              <span className="text-signal-red font-semibold">anomaly score</span>
              <span className="text-ink-50 mx-1.5">=</span>
              max reconstruction error over last 3 timesteps
            </p>
            <div className="h-px w-14 bg-paper-300" />
          </div>
          <p className="text-sm text-ink-50 text-center mt-1.5">
            Threshold: 1.997 &middot; 3-seed ensemble &middot; 226 drift-free training products
          </p>
        </div>
      </div>

      <StatLine className="justify-center">
        <span className="font-mono text-4xl font-semibold text-ink-300">0.41</span>
        <span className="text-lg text-ink-50">month avg detection delay &middot; fastest of all detectors</span>
      </StatLine>
    </div>
  )
}

/* ════════════════════════════════════════════════════════════════════
   SLIDE 4 — LSTM-AE Detection
   ════════════════════════════════════════════════════════════════════ */
function SlideLSTMDetect() {
  const W = 560, H = 180
  const X0 = 50, X1 = 530, Y0 = 15, Y1 = 155
  const maxRecon = Math.max(...LSTM_RECON) * 1.15

  const obsPath = dataPath(LSTM_OBS, X0, X1, Y0, Y1, 0, 1)
  const reconPath = dataPath(LSTM_RECON, X0, X1, Y0, Y1, 0, maxRecon)
  const threshY = Y0 + (1 - LSTM_THRESH / maxRecon) * (Y1 - Y0)

  // Interpolate exact crossing point between the sample before and after threshold
  const crossIdxRaw = LSTM_RECON.findIndex(v => v >= LSTM_THRESH)
  const crossIdx = crossIdxRaw
  const crossFrac = (() => {
    if (crossIdxRaw <= 0) return crossIdxRaw
    const prev = LSTM_RECON[crossIdxRaw - 1], cur = LSTM_RECON[crossIdxRaw]
    return crossIdxRaw - 1 + (LSTM_THRESH - prev) / (cur - prev)
  })()
  const crossX = crossIdx >= 0 ? X0 + (crossFrac / (LSTM_RECON.length - 1)) * (X1 - X0) : 0
  const peakReconY = Y0 + (1 - Math.max(...LSTM_RECON) / maxRecon) * (Y1 - Y0)

  const containerRef = useSlideTimeline((tl, el) => {
    tl.from('.gs-label', { autoAlpha: 0, x: -10, duration: 0.3 }, 0.1)
      .from('.gs-heading', { autoAlpha: 0, y: 24, duration: 0.5 }, 0.15)
      .from('.gs-caption', { autoAlpha: 0, y: 16, duration: 0.4 }, 0.3)
      .from('.gs-chart', { autoAlpha: 0, y: 16, duration: 0.4 }, 0.45)

    const obsLine = el.querySelector('.gs-obs-line') as SVGPathElement | null
    if (obsLine) {
      const len = obsLine.getTotalLength()
      tl.fromTo('.gs-obs-line',
        { strokeDasharray: len, strokeDashoffset: len },
        { strokeDashoffset: 0, duration: 1.2, ease: 'power2.inOut' }, 0.6)
    }
    const reconLine = el.querySelector('.gs-recon-line') as SVGPathElement | null
    if (reconLine) {
      const len = reconLine.getTotalLength()
      tl.fromTo('.gs-recon-line',
        { strokeDasharray: len, strokeDashoffset: len },
        { strokeDashoffset: 0, duration: 1.5, ease: 'power2.inOut' }, 0.8)
    }
    tl.from('.gs-thresh', { autoAlpha: 0, duration: 0.4 }, 1.5)
    if (crossIdx >= 0) {
      tl.from('.gs-cross', { autoAlpha: 0, scale: 0, duration: 0.4, svgOrigin: `${crossX} ${threshY}` }, 1.8)
        .to('.gs-cross-ring', { scale: 1.8, autoAlpha: 0, duration: 0.8, ease: 'power1.out', svgOrigin: `${crossX} ${threshY}` }, 2.0)
    }
    tl.from('.gs-stat', { autoAlpha: 0, y: 10, duration: 0.3 }, '>-0.1')
  })

  return (
    <div ref={containerRef} className="flex-1 flex flex-col min-h-0">
      <SlideLabel num="08" label="LSTM-AE Detection" />
      <h2 className="gs-heading font-display text-4xl md:text-5xl leading-tight mb-3">
        Reconstruction error <span className="italic text-ink-100">reveals drift</span>
      </h2>
      <p className="gs-caption text-lg text-ink-100 leading-relaxed mb-5">
        When the autoencoder can&rsquo;t reconstruct what it learned as normal, something changed.
      </p>

      <div className="gs-chart flex-1 bg-paper-100 border border-paper-300 rounded-xl p-4 overflow-hidden">
        <div className="flex gap-4 mb-2 text-xs text-ink-50">
          <span className="flex items-center gap-2"><span className="w-4 h-0.5 inline-block rounded" style={{ backgroundColor: INK.deep }} /> Sentiment</span>
          <span className="flex items-center gap-2"><span className="w-4 h-0.5 inline-block rounded" style={{ backgroundColor: SIG.red }} /> Recon. Error</span>
          <span className="flex items-center gap-2"><span className="w-4 border-t border-dashed inline-block" style={{ borderColor: SIG.red }} /> Threshold</span>
        </div>
        <svg viewBox={`0 0 ${W} ${H}`} width="100%" className="overflow-visible">
          {[0, 0.25, 0.5, 0.75, 1.0].map(v => {
            const y = Y0 + (1 - v) * (Y1 - Y0)
            return <line key={v} x1={X0} x2={X1} y1={y} y2={y} stroke={PAP.bone} strokeDasharray="3 3" />
          })}
          <line className="gs-thresh" x1={X0} x2={X1} y1={threshY} y2={threshY}
            stroke={SIG.red} strokeWidth={1.5} strokeDasharray="6 4" opacity={0.7}
          />
          <text className="gs-thresh" x={X1 + 4} y={threshY + 3} fontSize="9" fill={SIG.red} fontFamily="JetBrains Mono">&theta;</text>
          <path className="gs-obs-line" d={obsPath} fill="none" stroke={INK.deep} strokeWidth={1.5} strokeLinecap="round" />
          <path className="gs-recon-line" d={reconPath} fill="none" stroke={SIG.red} strokeWidth={2.5} strokeLinecap="round" />
          {crossIdx >= 0 && (
            <g className="gs-cross">
              <circle className="gs-cross-ring" cx={crossX} cy={threshY} r={8} fill="none" stroke={SIG.red} strokeWidth={2} />
              <circle cx={crossX} cy={threshY} r={4} fill={SIG.red} />
              <text x={crossX} y={Y0 + 0.125 * (Y1 - Y0)} textAnchor="middle" fontSize="10" fontWeight="600" fill={SIG.red} fontFamily="JetBrains Mono">
                DRIFT
              </text>
            </g>
          )}
          {[0, 5, 10, 15, 19].map(i => (
            <text key={i} x={X0 + (i / 19) * (X1 - X0)} y={Y1 + 14} textAnchor="middle" fontSize="8" fill={INK.dim} fontFamily="JetBrains Mono">
              t{i}
            </text>
          ))}
        </svg>
      </div>

      <StatLine className="justify-center">
        <span className="font-mono text-3xl font-semibold text-signal-red">46.0%</span>
        <span className="text-base text-ink-50">recall &middot; best on transient drift (50%) &middot; fastest delay (0.41 months)</span>
      </StatLine>
    </div>
  )
}

/* ════════════════════════════════════════════════════════════════════
   SLIDE 5 — CUSUM Architecture
   ════════════════════════════════════════════════════════════════════ */
function SlideCUSUMArch() {
  /* Layout constants */
  const VW = 660, VH = 215
  const X0 = 52, X1 = 635, N = CUSUM_OBS.length

  /* Upper panel: observations (y 18–88) */
  const OY0 = 18, OY1 = 88
  const obsPath = dataPath(CUSUM_OBS, X0, X1, OY0, OY1, 0.15, 0.72)
  const baseY = OY0 + (1 - (0.6 - 0.15) / (0.72 - 0.15)) * (OY1 - OY0)

  /* Lower panel: CUSUM accumulation (y 112–195) */
  const CY0 = 112, CY1 = 195
  const maxC = Math.max(...CUSUM_VALS) * 1.15
  const cusLine = dataPath(CUSUM_VALS, X0, X1, CY0, CY1, 0, maxC)
  const cusArea = cusLine + ` L${X1},${CY1} L${X0},${CY1} Z`
  const threshY = CY0 + (1 - CUSUM_THRESH / maxC) * (CY1 - CY0)

  /* Crossing */
  const crossIdx = CUSUM_VALS.findIndex(v => v >= CUSUM_THRESH)
  const crossX = X0 + (crossIdx / (N - 1)) * (X1 - X0)
  const crossNorm = (crossX - X0) / (X1 - X0)

  /* Per-point data for dots + deviation arrows */
  const pts = CUSUM_OBS.map((v, i) => ({
    x: X0 + (i / (N - 1)) * (X1 - X0),
    y: OY0 + (1 - (v - 0.15) / (0.72 - 0.15)) * (OY1 - OY0),
    dev: 0.6 - v,
  }))

  const containerRef = useSlideTimeline((tl, el) => {
    /* header */
    tl.from('.gs-label', { autoAlpha: 0, x: -10, duration: 0.3 }, 0.1)
      .from('.gs-heading', { autoAlpha: 0, y: 24, duration: 0.5 }, 0.15)
      .from('.gs-caption', { autoAlpha: 0, y: 12, duration: 0.35 }, 0.3)
      .from('.gs-viz', { autoAlpha: 0, y: 14, duration: 0.4 }, 0.4)

    /* baseline */
    tl.from('.gs-base', { autoAlpha: 0, duration: 0.2 }, 0.5)

    /* observation line draw */
    const obsEl = el.querySelector('.gs-obs') as SVGPathElement | null
    if (obsEl) {
      const len = obsEl.getTotalLength()
      tl.fromTo('.gs-obs',
        { strokeDasharray: len, strokeDashoffset: len },
        { strokeDashoffset: 0, duration: 1.4, ease: 'none' }, 0.55)
    }

    /* data dots stagger */
    tl.from('.gs-dot', {
      autoAlpha: 0, scale: 0, transformOrigin: 'center',
      stagger: 0.04, duration: 0.15,
    }, 0.6)

    /* deviation arrows */
    tl.from('.gs-dev', {
      autoAlpha: 0, scaleY: 0, transformOrigin: 'top center',
      stagger: 0.04, duration: 0.22,
    }, 1.0)

    /* threshold */
    tl.from('.gs-thresh', { autoAlpha: 0, duration: 0.25 }, 1.1)

    /* CUSUM area + line progressive reveal */
    tl.fromTo('.gs-cus-clip rect',
      { attr: { width: 0 } },
      { attr: { width: X1 - X0 + 10 }, duration: 1.5, ease: 'power1.inOut' }, 1.25)

    /* drift badge */
    tl.from('.gs-drift', {
      autoAlpha: 0, scale: 0.7, transformOrigin: 'center',
      duration: 0.4, ease: 'back.out(1.5)',
    }, 2.45)

    /* step labels */
    tl.from('.gs-step', {
      autoAlpha: 0, y: 5, stagger: 0.12, duration: 0.25,
    }, 0.65)

    /* formula + stat */
    tl.from('.gs-formula', { autoAlpha: 0, y: 10, duration: 0.35 }, 2.6)
    tl.from('.gs-stat', { autoAlpha: 0, y: 10, duration: 0.3 }, '>-0.1')
  })

  return (
    <div ref={containerRef} className="flex-1 flex flex-col min-h-0">
      <SlideLabel num="09" label="CUSUM" />
      <h2 className="gs-heading font-display text-4xl md:text-5xl leading-tight mb-2">
        Accumulate doubt. <span className="italic text-ink-100">Signal shift.</span>
      </h2>
      <p className="gs-caption text-sm text-ink-100 leading-relaxed mb-4">
        Deviations from baseline accumulate&thinsp;&mdash;&thinsp;cross the threshold, flag the drift.
      </p>

      <div className="gs-viz flex-1 bg-paper-100 border border-paper-300 rounded-xl p-4 overflow-hidden">
        <svg viewBox={`0 0 ${VW} ${VH}`} width="100%" className="overflow-visible">
          <defs>
            <clipPath id="gs-cus-clip" className="gs-cus-clip">
              <rect x={X0} y={0} width={0} height={VH} />
            </clipPath>
            <linearGradient id="gs-cus-grad"
              gradientUnits="userSpaceOnUse" x1={X0} x2={X1} y1={0} y2={0}>
              <stop offset={Math.max(0, crossNorm - 0.02)} stopColor={SIG.teal} />
              <stop offset={Math.min(1, crossNorm + 0.02)} stopColor={SIG.red} />
            </linearGradient>
          </defs>

          {/* ── Upper: Observations ── */}
          <line className="gs-base" x1={X0} x2={X1} y1={baseY} y2={baseY}
            stroke={INK.dim} strokeDasharray="4 3" strokeWidth={0.8} opacity={0.4} />
          <text className="gs-base" x={X0 - 7} y={baseY + 3.5} textAnchor="end"
            fontSize="8" fontFamily="JetBrains Mono" fill={INK.dim} opacity={0.55}>&mu;&#x2080;</text>

          <path className="gs-obs" d={obsPath} fill="none"
            stroke={INK.med} strokeWidth={1.8} strokeLinecap="round" opacity={0.6} />

          {pts.map((p, i) => (
            <circle key={i} className="gs-dot" cx={p.x} cy={p.y} r={2.2}
              fill={p.dev > 0.05 ? SIG.red : INK.dim}
              opacity={p.dev > 0.05 ? 0.55 : 0.25} />
          ))}

          {pts.filter(p => p.dev > 0.05).map((p, i) => (
            <line key={i} className="gs-dev"
              x1={p.x} y1={baseY} x2={p.x} y2={p.y}
              stroke={SIG.red} strokeWidth={1} opacity={0.22} />
          ))}

          {/* separator */}
          <line x1={X0} x2={X1} y1={100} y2={100}
            stroke={PAP.bone} strokeWidth={0.5} opacity={0.5} />

          {/* ── Lower: CUSUM Accumulation ── */}
          <line className="gs-thresh" x1={X0} x2={X1} y1={threshY} y2={threshY}
            stroke={INK.dim} strokeDasharray="5 4" strokeWidth={0.8} />
          <text className="gs-thresh" x={X0 - 7} y={threshY + 3.5} textAnchor="end"
            fontSize="8" fontFamily="JetBrains Mono" fill={INK.dim}>h</text>

          <g clipPath="url(#gs-cus-clip)">
            <path d={cusArea} fill="url(#gs-cus-grad)" fillOpacity={0.09} />
            <path d={cusLine} fill="none"
              stroke="url(#gs-cus-grad)" strokeWidth={2.5} strokeLinecap="round" />
          </g>

          {crossIdx >= 0 && (
            <g className="gs-drift">
              <rect x={crossX - 26} y={threshY - 25} width={52} height={16} rx={8}
                fill={SIG.red} fillOpacity={0.92} />
              <text x={crossX} y={threshY - 14} textAnchor="middle" fill="#FDFCFA"
                fontSize={8} fontFamily="JetBrains Mono" fontWeight={600}
                letterSpacing="0.06em">DRIFT</text>
            </g>
          )}

          {/* step labels positioned at meaningful locations */}
          {[
            { x: X0 + 28,  y: OY1 + 5,  t: 'OBSERVE',    c: INK.dim  },
            { x: pts[13]?.x ?? 430, y: OY0 - 4, t: 'DEVIATE', c: SIG.red  },
            { x: X0 + (X1 - X0) * 0.35, y: CY1 + 12, t: 'ACCUMULATE', c: SIG.teal },
            { x: Math.min(crossX + 60, X1 - 25), y: threshY + 18, t: 'SIGNAL', c: SIG.red },
          ].map((s, i) => (
            <text key={i} className="gs-step" x={s.x} y={s.y}
              textAnchor="middle" fontSize="7" fontFamily="JetBrains Mono"
              fill={s.c} letterSpacing="0.12em" fontWeight="500" opacity={0.65}>{s.t}</text>
          ))}
        </svg>
      </div>

      <div className="gs-formula mt-3 text-center">
        <p className="font-mono text-[15px] text-ink-200">
          <span className="font-semibold" style={{ color: SIG.teal }}>S⁺ₜ</span>
          <span className="text-ink-50"> = </span>max(0, S⁺ₜ₋₁ + (zₜ &minus; k))
          <span className="text-ink-50 mx-2">&middot;</span>
          k = 0.50
          <span className="text-ink-50 mx-2">&middot;</span>
          h = 0.50
        </p>
      </div>

      <div className="gs-stat flex items-baseline justify-center gap-3 mt-auto pt-4">
        <span className="font-mono text-3xl font-semibold text-ink-300">0</span>
        <span className="text-base text-ink-50">training data needed &middot; runs on raw z-scores alone</span>
      </div>
    </div>
  )
}

/* ════════════════════════════════════════════════════════════════════
   SLIDE 6 — CUSUM Detection
   ════════════════════════════════════════════════════════════════════ */
function Slide4() {
  const W = 560, H = 180
  const X0 = 50, X1 = 530, Y0 = 15, Y1 = 155
  const maxCusum = Math.max(...CUSUM_VALS) * 1.15

  const obsPath = dataPath(CUSUM_OBS, X0, X1, Y0, Y1, 0, 1)
  const cusumPath = dataPath(CUSUM_VALS, X0, X1, Y0, Y1, 0, maxCusum)
  const threshY = Y0 + (1 - CUSUM_THRESH / maxCusum) * (Y1 - Y0)

  // Find crossing index
  const crossIdx = CUSUM_VALS.findIndex(v => v >= CUSUM_THRESH)
  const crossX = crossIdx >= 0 ? X0 + (crossIdx / (CUSUM_VALS.length - 1)) * (X1 - X0) : 0

  const containerRef = useSlideTimeline((tl, el) => {
    tl.from('.gs-label', { autoAlpha: 0, x: -10, duration: 0.3 }, 0.1)
      .from('.gs-heading', { autoAlpha: 0, y: 24, duration: 0.5 }, 0.15)
      .from('.gs-caption', { autoAlpha: 0, y: 16, duration: 0.4 }, 0.3)
      .from('.gs-chart', { autoAlpha: 0, y: 16, duration: 0.4 }, 0.45)

    // Draw observation line
    const obsLine = el.querySelector('.gs-obs-line') as SVGPathElement | null
    if (obsLine) {
      const len = obsLine.getTotalLength()
      tl.fromTo('.gs-obs-line',
        { strokeDasharray: len, strokeDashoffset: len },
        { strokeDashoffset: 0, duration: 1.2, ease: 'power2.inOut' }, 0.6)
    }
    // Draw CUSUM line
    const cusumLine = el.querySelector('.gs-cusum-line') as SVGPathElement | null
    if (cusumLine) {
      const len = cusumLine.getTotalLength()
      tl.fromTo('.gs-cusum-line',
        { strokeDasharray: len, strokeDashoffset: len },
        { strokeDashoffset: 0, duration: 1.5, ease: 'power2.inOut' }, 0.8)
    }
    // Threshold appears
    tl.from('.gs-thresh', { autoAlpha: 0, duration: 0.4 }, 1.5)
    // Crossing point pulses
    if (crossIdx >= 0) {
      tl.from('.gs-cross', { autoAlpha: 0, scale: 0, duration: 0.4, svgOrigin: `${crossX} ${threshY}` }, 1.8)
        .to('.gs-cross-ring', { scale: 1.8, autoAlpha: 0, duration: 0.8, ease: 'power1.out', svgOrigin: `${crossX} ${threshY}` }, 2.0)
    }
    tl.from('.gs-stat', { autoAlpha: 0, y: 10, duration: 0.3 }, '>-0.1')
  })

  return (
    <div ref={containerRef} className="flex-1 flex flex-col min-h-0">
      <SlideLabel num="10" label="CUSUM Detection" />
      <h2 className="gs-heading font-display text-4xl md:text-5xl leading-tight mb-3">
        The accumulator <span className="italic text-ink-100">that never forgets</span>
      </h2>
      <p className="gs-caption text-lg text-ink-100 leading-relaxed mb-5">
        Two-sided cumulative sum detects sustained sentiment shifts per aspect.
      </p>

      <div className="gs-chart flex-1 bg-paper-100 border border-paper-300 rounded-xl p-4 overflow-hidden">
        <div className="flex gap-4 mb-2 text-xs text-ink-50">
          <span className="flex items-center gap-2"><span className="w-4 h-0.5 inline-block rounded" style={{ backgroundColor: INK.deep }} /> Observation</span>
          <span className="flex items-center gap-2"><span className="w-4 h-0.5 inline-block rounded" style={{ backgroundColor: SIG.red }} /> CUSUM S⁻</span>
          <span className="flex items-center gap-2"><span className="w-4 border-t border-dashed inline-block" style={{ borderColor: SIG.red }} /> Threshold h</span>
        </div>
        <svg viewBox={`0 0 ${W} ${H}`} width="100%" className="overflow-visible">
          {/* Gridlines */}
          {[0, 0.25, 0.5, 0.75, 1.0].map(v => {
            const y = Y0 + (1 - v) * (Y1 - Y0)
            return <line key={v} x1={X0} x2={X1} y1={y} y2={y} stroke={PAP.bone} strokeDasharray="3 3" />
          })}
          {/* Threshold line */}
          <line className="gs-thresh" x1={X0} x2={X1} y1={threshY} y2={threshY}
            stroke={SIG.red} strokeWidth={1.5} strokeDasharray="6 4" opacity={0.7}
          />
          <text className="gs-thresh" x={X1 + 4} y={threshY + 3} fontSize="9" fill={SIG.red} fontFamily="JetBrains Mono">h</text>
          {/* Observation line */}
          <path className="gs-obs-line" d={obsPath} fill="none" stroke={INK.deep} strokeWidth={1.5} strokeLinecap="round" />
          {/* CUSUM accumulation line */}
          <path className="gs-cusum-line" d={cusumPath} fill="none" stroke={SIG.red} strokeWidth={2.5} strokeLinecap="round" />
          {/* Crossing point */}
          {crossIdx >= 0 && (
            <g className="gs-cross">
              <circle className="gs-cross-ring" cx={crossX} cy={threshY} r={8} fill="none" stroke={SIG.red} strokeWidth={2} />
              <circle cx={crossX} cy={threshY} r={4} fill={SIG.red} />
              <text x={crossX} y={threshY - 14} textAnchor="middle" fontSize="10" fontWeight="600" fill={SIG.red} fontFamily="JetBrains Mono">
                DRIFT
              </text>
            </g>
          )}
          {/* X-axis time labels */}
          {[0, 5, 10, 15, 19].map(i => (
            <text key={i} x={X0 + (i / 19) * (X1 - X0)} y={Y1 + 14} textAnchor="middle" fontSize="8" fill={INK.dim} fontFamily="JetBrains Mono">
              t{i}
            </text>
          ))}
        </svg>
      </div>

      <StatLine className="justify-center">
        <span className="font-mono text-3xl font-semibold text-signal-teal">62.5%</span>
        <span className="text-base text-ink-50">recall &middot; best on persistent and multi-aspect drift</span>
      </StatLine>
    </div>
  )
}

/* ════════════════════════════════════════════════════════════════════
   SLIDE 6 — Dual-Detector Ensemble
   ════════════════════════════════════════════════════════════════════ */
function Slide5() {
  const maxR = 0.7
  const barW = 80

  const maxDelay = 1.1
  const active = DETECTORS.filter(d => d.active)

  const containerRef = useSlideTimeline((tl, _el) => {
    tl.from('.gs-label', { autoAlpha: 0, x: -10, duration: 0.3 }, 0.1)
      .from('.gs-heading', { autoAlpha: 0, y: 24, duration: 0.5 }, 0.15)
      .from('.gs-caption', { autoAlpha: 0, y: 16, duration: 0.4 }, 0.3)
      .from('.gs-bars', { autoAlpha: 0, y: 16, duration: 0.4 }, 0.45)
      .from('.gs-bar-fill', { scaleY: 0, stagger: 0.12, duration: 0.6 }, 0.6)
      .to('.gs-faded', { opacity: 0.3, duration: 0.4 }, 1.4)
      .from('.gs-latency', { autoAlpha: 0, y: 16, duration: 0.4 }, 1.0)
      .from('.gs-lat-bar', { scaleX: 0, stagger: 0.15, duration: 0.7 }, 1.2)
      .from('.gs-lat-label', { autoAlpha: 0, x: -8, stagger: 0.15, duration: 0.3 }, 1.6)
      .from('.gs-alert', { autoAlpha: 0, y: 10, stagger: 0.1, duration: 0.35 }, 2.0)
      .from('.gs-stat', { autoAlpha: 0, y: 10, duration: 0.3 }, '>-0.1')
  })

  return (
    <div ref={containerRef} className="flex-1 flex flex-col min-h-0 items-center text-center">
      <SlideLabel num="12" label="Dual-Detector Ensemble" />
      <h2 className="gs-heading font-display text-4xl md:text-5xl leading-tight mb-3">
        One detector <span className="italic text-ink-100">isn't enough</span>
      </h2>
      <p className="gs-caption text-lg text-ink-100 leading-relaxed mb-5">
        LSTM-AE catches transient anomalies fast. CUSUM confirms persistent degradation.
      </p>

      <div className="grid grid-cols-2 gap-5 flex-1 min-h-0 items-start w-full">
        {/* Recall bar chart */}
        <div className="gs-bars bg-paper-100 border border-paper-300 rounded-xl p-5 flex flex-col">
          <p className="font-mono text-[10px] uppercase tracking-[0.15em] text-ink-50 mb-4">Recall</p>
          <div className="flex items-end justify-center gap-6 flex-1 min-h-0">
            {DETECTORS.map(d => {
              const h = (d.r / maxR) * 150
              return (
                <div key={d.m} className={`flex flex-col items-center ${d.active ? '' : 'gs-faded'}`}>
                  <span className="font-mono text-sm font-semibold text-ink-300 mb-1">{(d.r * 100).toFixed(1)}%</span>
                  <div className="gs-bar-fill rounded-t-md" style={{
                    width: barW, height: h, backgroundColor: d.c,
                    transformOrigin: 'bottom',
                    opacity: d.active ? 1 : 0.3,
                  }} />
                  <span className="text-xs text-ink-200 mt-2 text-center font-medium">{d.m}</span>
                </div>
              )
            })}
          </div>
        </div>

        {/* Detection latency comparison */}
        <div className="gs-latency bg-paper-100 border border-paper-300 rounded-xl p-5 flex flex-col">
          <p className="font-mono text-[10px] uppercase tracking-[0.15em] text-ink-50 mb-4">Detection Latency</p>
          <div className="flex flex-col gap-5 flex-1 justify-center">
            {active.map(d => {
              const pct = (d.d / maxDelay) * 100
              return (
                <div key={d.m} className="space-y-1.5">
                  <div className="flex items-baseline justify-between">
                    <span className="font-mono text-xs font-medium text-ink-200">{d.m}</span>
                    <span className="gs-lat-label font-mono text-sm font-semibold text-ink-300">{d.d.toFixed(2)}m</span>
                  </div>
                  <div className="relative h-7 bg-paper-200/60 rounded-md overflow-hidden">
                    <div className="gs-lat-bar absolute inset-y-0 left-0 rounded-md" style={{
                      width: `${pct}%`, backgroundColor: d.c, opacity: 0.85,
                      transformOrigin: 'left',
                    }} />
                  </div>
                </div>
              )
            })}
            {/* Speed callout */}
            <div className="flex items-center gap-2 pt-2 border-t border-paper-300">
              <svg width="16" height="16" viewBox="0 0 16 16" fill="none" className="shrink-0">
                <circle cx="8" cy="8" r="6.5" stroke={INK.med} strokeWidth="1.2" opacity="0.7" />
                <path d="M8 4.5V8l2.5 1.5" stroke={INK.med} strokeWidth="1.2" strokeLinecap="round" strokeLinejoin="round" opacity="0.7" />
              </svg>
              <p className="font-mono text-xs text-ink-200">
                LSTM-AE fires <span className="font-semibold text-ink-300">2.3× faster</span>, giving early warning before CUSUM confirms
              </p>
            </div>
          </div>
        </div>
      </div>

      {/* Alert escalation strip */}
      <div className="gs-alert mt-4 p-4 rounded-xl bg-paper-200/60 border border-paper-300 flex items-center justify-center gap-6 flex-wrap w-full">
        <span className="font-mono text-[10px] uppercase tracking-[0.15em] text-ink-50">Alert logic</span>
        <span className="flex items-center gap-2 text-sm">
          <span className="w-2 h-2 rounded-full" style={{ backgroundColor: DET.lstm }} />
          <span className="text-ink-100">LSTM-AE only &rarr;</span>
          <span className="font-mono font-semibold text-signal-amber">Watch</span>
        </span>
        <span className="flex items-center gap-2 text-sm">
          <span className="w-2 h-2 rounded-full" style={{ backgroundColor: DET.cusum }} />
          <span className="text-ink-100">CUSUM fires &rarr;</span>
          <span className="font-mono font-semibold text-signal-red">Alert</span>
        </span>
        <span className="flex items-center gap-2 text-sm">
          <span className="w-2 h-2 rounded-full bg-ink-300" />
          <span className="text-ink-100">Both fire &rarr;</span>
          <span className="font-mono font-bold text-signal-red">Critical</span>
        </span>
      </div>

      <StatLine>
        <span className="text-base text-ink-50">
          <span className="font-mono font-semibold text-signal-amber">Watch</span> &rarr;{' '}
          <span className="font-mono font-semibold text-signal-red">Alert</span> &rarr;{' '}
          <span className="font-mono font-bold text-signal-red">Critical</span>
          <span className="ml-3 text-ink-50">escalation on 200 semi-synthetic cases</span>
        </span>
      </StatLine>
    </div>
  )
}

/* ════════════════════════════════════════════════════════════════════
   SLIDE 7 — Explainability
   ════════════════════════════════════════════════════════════════════ */
function Slide6() {
  const maxDelta = Math.max(...DELTAS.map(d => Math.abs(d.d)))

  const containerRef = useSlideTimeline((tl, _el) => {
    tl.from('.gs-label', { autoAlpha: 0, x: -10, duration: 0.3 }, 0.1)
      .from('.gs-heading', { autoAlpha: 0, y: 24, duration: 0.5 }, 0.15)
      .from('.gs-caption', { autoAlpha: 0, y: 16, duration: 0.4 }, 0.3)
      .from('.gs-delta-row', { autoAlpha: 0, x: -20, stagger: 0.1, duration: 0.4 }, 0.5)
      .from('.gs-quote', { autoAlpha: 0, x: 20, stagger: 0.15, duration: 0.4 }, 0.8)
      .from('.gs-stat', { autoAlpha: 0, y: 10, duration: 0.3 }, '>-0.1')
  })

  return (
    <div ref={containerRef} className="flex-1 flex flex-col min-h-0">
      <SlideLabel num="13" label="Explainability" />
      <h2 className="gs-heading font-display text-3xl md:text-4xl leading-tight mb-2">
        Every alert speaks <span className="italic text-ink-100">customer language</span>
      </h2>
      <p className="gs-caption text-base text-ink-100 leading-relaxed mb-4">
        Aspect deltas and real review evidence ground every detection.
      </p>

      <div className="grid grid-cols-[1fr_1fr] gap-5 flex-1 min-h-0 items-center">
        {/* Aspect deltas */}
        <div className="bg-paper-100 border border-paper-300 rounded-xl p-6 flex flex-col">
          <p className="font-mono text-xs uppercase tracking-wide text-ink-50 mb-5">Aspect Delta Ranking</p>
          <div className="space-y-4 flex flex-col justify-center">
            {DELTAS.map(({ a, d }) => (
              <div key={a} className="gs-delta-row flex items-center gap-3">
                <span className="w-3 h-3 rounded-full flex-shrink-0" style={{ backgroundColor: AC[a] || INK.med }} />
                <span className="text-sm text-ink-200 w-28 capitalize">{a}</span>
                <div className="flex-1 h-3.5 bg-paper-200 rounded-full overflow-hidden">
                  <div className="h-full rounded-full" style={{
                    width: `${(Math.abs(d) / maxDelta) * 100}%`,
                    backgroundColor: d < 0 ? SIG.red : SIG.teal,
                  }} />
                </div>
                <span className={`font-mono text-sm w-14 text-right ${d < 0 ? 'text-signal-red' : 'text-signal-teal'}`}>
                  {d > 0 ? '+' : ''}{d.toFixed(2)}
                </span>
              </div>
            ))}
          </div>
          <p className="gs-stat text-xs text-ink-50 mt-4">Avg. sentiment 3 months before vs after drift</p>
        </div>

        {/* Review evidence */}
        <div className="flex flex-col gap-3 justify-center min-h-0 overflow-hidden">
          <div className="gs-quote px-5 py-4 rounded-xl bg-paper-100 border border-paper-300">
            <div className="flex items-center gap-2.5 mb-2">
              <span className="px-2.5 py-0.5 rounded-full text-xs text-white font-medium" style={{ backgroundColor: AC.connectivity }}>connectivity</span>
              <span className="text-xs text-ink-50">★★★ &middot; 2016-03</span>
            </div>
            <p className="text-sm text-ink-200 leading-relaxed italic">
              &ldquo;Bluetooth keeps disconnecting from my car. Have to reboot every time...&rdquo;
            </p>
          </div>
          <div className="gs-quote px-5 py-4 rounded-xl bg-paper-100 border border-paper-300">
            <div className="flex items-center gap-2.5 mb-2">
              <span className="px-2.5 py-0.5 rounded-full text-xs text-white font-medium" style={{ backgroundColor: AC.battery }}>battery</span>
              <span className="text-xs text-ink-50">★★ &middot; 2016-03</span>
            </div>
            <p className="text-sm text-ink-200 leading-relaxed italic">
              &ldquo;Battery life is terrible now. Heats up constantly. Falls WAY short of expectations.&rdquo;
            </p>
          </div>
          <div className="gs-quote px-5 py-4 rounded-xl bg-paper-100 border border-paper-300">
            <div className="flex items-center gap-2.5 mb-2">
              <span className="px-2.5 py-0.5 rounded-full text-xs text-white font-medium" style={{ backgroundColor: AC.audio }}>audio</span>
              <span className="text-xs text-ink-50">★★ &middot; 2016-04</span>
            </div>
            <p className="text-sm text-ink-200 leading-relaxed italic">
              &ldquo;Speaker crackles at any volume. Previous phone was much better.&rdquo;
            </p>
          </div>
        </div>
      </div>
    </div>
  )
}

/* ════════════════════════════════════════════════════════════════════
   SLIDE 8 — Business Value
   ════════════════════════════════════════════════════════════════════ */
function SlideBusinessValue() {
  const W = 560, H = 180
  const X0 = 50, X1 = 530, Y0 = 15, Y1 = 155
  const vMin = 0, vMax = 0.85

  /* Shared pre-drift sentiment (months 0–10) */
  const SHARED  = [.68,.70,.65,.72,.67,.69,.71,.66,.68,.64,.55]
  /* Post-drift without monitoring — continued decline */
  const DECLINE = [.55,.48,.41,.35,.30,.26,.23,.21]
  /* Post-drift with SentinelDrift — alert, fix, recovery */
  const RECOVER = [.55,.50,.46,.48,.54,.59,.62,.64]

  const xDrift = X0 + (10 / 17) * (X1 - X0)
  const sharedP  = dataPath(SHARED,  X0,     xDrift, Y0, Y1, vMin, vMax)
  const declineP = dataPath(DECLINE, xDrift, X1,     Y0, Y1, vMin, vMax)
  const recoverP = dataPath(RECOVER, xDrift, X1,     Y0, Y1, vMin, vMax)

  /* Fill polygon between the two futures */
  const fillPoly = (() => {
    const pts: string[] = []
    for (let i = 0; i < RECOVER.length; i++) {
      const x = xDrift + (i / (RECOVER.length - 1)) * (X1 - xDrift)
      const y = Y0 + (1 - (RECOVER[i] - vMin) / (vMax - vMin)) * (Y1 - Y0)
      pts.push(`${x.toFixed(1)},${y.toFixed(1)}`)
    }
    for (let i = DECLINE.length - 1; i >= 0; i--) {
      const x = xDrift + (i / (DECLINE.length - 1)) * (X1 - xDrift)
      const y = Y0 + (1 - (DECLINE[i] - vMin) / (vMax - vMin)) * (Y1 - Y0)
      pts.push(`${x.toFixed(1)},${y.toFixed(1)}`)
    }
    return pts.join(' ')
  })()

  /* Key coordinates */
  const yAt = (v: number) => Y0 + (1 - (v - vMin) / (vMax - vMin)) * (Y1 - Y0)
  const driftY     = yAt(0.55)
  const fixIdx     = 2                 // month 12 — fix shipped
  const fixX       = xDrift + (fixIdx / (RECOVER.length - 1)) * (X1 - xDrift)
  const fixY       = yAt(RECOVER[fixIdx])
  const decEndY    = yAt(DECLINE[DECLINE.length - 1])
  const recEndY    = yAt(RECOVER[RECOVER.length - 1])

  const containerRef = useSlideTimeline((tl, el) => {
    tl.from('.gs-label', { autoAlpha: 0, x: -10, duration: 0.3 }, 0.1)
      .from('.gs-heading', { autoAlpha: 0, y: 24, duration: 0.5 }, 0.15)
      .from('.gs-caption', { autoAlpha: 0, y: 16, duration: 0.4 }, 0.3)
      .from('.gs-chart', { autoAlpha: 0, y: 16, duration: 0.4 }, 0.45)

    /* Draw shared history */
    const shared = el.querySelector('.gs-shared-line') as SVGPathElement | null
    if (shared) {
      const len = shared.getTotalLength()
      tl.fromTo('.gs-shared-line',
        { strokeDasharray: len, strokeDashoffset: len },
        { strokeDashoffset: 0, duration: 1.2, ease: 'power2.inOut' }, 0.6)
    }

    /* Detection pulse */
    tl.from('.gs-detect', { autoAlpha: 0, scale: 0, duration: 0.4, svgOrigin: `${xDrift} ${driftY}` }, 1.6)
      .to('.gs-detect-ring', { scale: 2, autoAlpha: 0, duration: 0.8, ease: 'power1.out', svgOrigin: `${xDrift} ${driftY}` }, 1.8)

    /* Both futures appear after detection pulse */
    tl.from('.gs-decline-line', { autoAlpha: 0, duration: 0.8 }, 2.0)
    const rec = el.querySelector('.gs-recover-line') as SVGPathElement | null
    if (rec) {
      const len = rec.getTotalLength()
      tl.fromTo('.gs-recover-line',
        { strokeDasharray: len, strokeDashoffset: len },
        { strokeDashoffset: 0, duration: 1.0, ease: 'power2.inOut' }, 2.0)
    }

    tl.from('.gs-fix-marker', { autoAlpha: 0, scale: 0, duration: 0.3 }, 2.6)
      .from('.gs-fill-area',  { autoAlpha: 0, duration: 0.6 },          2.8)
      .from('.gs-end-label',  { autoAlpha: 0, x: -8, stagger: 0.1, duration: 0.3 }, 3.2)
      .from('.gs-stats-overlay', { autoAlpha: 0, y: -8, duration: 0.4 }, '>-0.3')
      .from('.gs-stat', { autoAlpha: 0, y: 10, duration: 0.3 }, '>-0.1')
  })

  return (
    <div ref={containerRef} className="flex-1 flex flex-col min-h-0">
      <SlideLabel num="15" label="Business Value" />
      <h2 className="gs-heading font-display text-4xl md:text-5xl leading-tight mb-3">
        Same drift. <span className="italic text-ink-100">Different outcomes.</span>
      </h2>
      <p className="gs-caption text-lg text-ink-100 leading-relaxed mb-5">
        The shaded gap is the cost of not monitoring.
      </p>

      <div className="gs-chart relative flex-1 bg-paper-100 border border-paper-300 rounded-xl p-4 overflow-hidden">
        <div className="gs-stats-overlay absolute top-3 right-3 text-right text-xs text-ink-50 leading-relaxed">
          <div><span className="font-mono font-semibold text-ink-300">328</span> products &middot; <span className="font-mono font-semibold text-ink-300">9</span> aspects &middot; real-time</div>
        </div>
        <div className="flex gap-4 mb-2 text-xs text-ink-50">
          <span className="flex items-center gap-2"><span className="w-4 h-0.5 inline-block rounded" style={{ backgroundColor: INK.deep }} /> Shared history</span>
          <span className="flex items-center gap-2"><span className="w-4 border-t border-dashed inline-block" style={{ borderColor: PAP.stone }} /> Without monitoring</span>
          <span className="flex items-center gap-2"><span className="w-4 h-0.5 inline-block rounded" style={{ backgroundColor: SIG.teal }} /> With SentinelDrift</span>
        </div>
        <svg viewBox={`0 0 ${W} ${H}`} width="100%" className="overflow-visible">
          {/* Grid */}
          {[0, 0.2, 0.4, 0.6, 0.8].map(v => (
            <line key={v} x1={X0} x2={X1} y1={yAt(v)} y2={yAt(v)} stroke={PAP.bone} strokeDasharray="3 3" />
          ))}
          {[0, 0.4, 0.8].map(v => (
            <text key={v} x={X0 - 8} y={yAt(v) + 3} textAnchor="end" fontSize="9" fill={INK.dim} fontFamily="JetBrains Mono">{v.toFixed(1)}</text>
          ))}
          {[0, 4, 8, 10, 14, 17].map(i => (
            <text key={i} x={X0 + (i / 17) * (X1 - X0)} y={Y1 + 14} textAnchor="middle" fontSize="8" fill={i === 10 ? SIG.red : INK.dim} fontFamily="JetBrains Mono">{`M${i}`}</text>
          ))}

          {/* Vertical split at drift point */}
          <line x1={xDrift} x2={xDrift} y1={Y0} y2={Y1} stroke={SIG.red} strokeWidth={0.75} strokeDasharray="3 3" opacity={0.25} />

          {/* Fill polygon — the protected value */}
          <polygon className="gs-fill-area" points={fillPoly} fill={SIG.teal} opacity={0.08} />

          {/* Shared history */}
          <path className="gs-shared-line" d={sharedP} fill="none" stroke={INK.deep} strokeWidth={2} strokeLinecap="round" />

          {/* Without monitoring — declining */}
          <path className="gs-decline-line" d={declineP} fill="none" stroke={PAP.stone} strokeWidth={1.5} strokeDasharray="6 4" strokeLinecap="round" />

          {/* With SentinelDrift — recovery */}
          <path className="gs-recover-line" d={recoverP} fill="none" stroke={SIG.teal} strokeWidth={2.5} strokeLinecap="round" />

          {/* Detection marker */}
          <g className="gs-detect">
            <circle className="gs-detect-ring" cx={xDrift} cy={driftY} r={8} fill="none" stroke={SIG.red} strokeWidth={2} />
            <circle cx={xDrift} cy={driftY} r={4} fill={SIG.red} />
            <text x={xDrift} y={Y0 - 4} textAnchor="middle" fontSize="10" fontWeight="600" fill={SIG.red} fontFamily="JetBrains Mono">DETECTED</text>
          </g>

          {/* Fix-shipped marker */}
          <g className="gs-fix-marker">
            <circle cx={fixX} cy={fixY} r={3.5} fill={SIG.teal} />
            <text x={fixX} y={fixY - 10} textAnchor="middle" fontSize="8" fontWeight="500" fill={SIG.teal} fontFamily="JetBrains Mono">FIX SHIPPED</text>
          </g>

          {/* End-of-path outcomes */}
          <g className="gs-end-label">
            <text x={X1 + 8} y={recEndY + 3} fontSize="9" fill={SIG.teal} fontFamily="JetBrains Mono" fontWeight="600">stable</text>
          </g>
          <g className="gs-end-label">
            <text x={X1 + 8} y={decEndY + 3} fontSize="9" fill={SIG.red} fontFamily="JetBrains Mono" fontWeight="500" opacity={0.55}>crisis</text>
          </g>
        </svg>
      </div>

    </div>
  )
}

/* ════════════════════════════════════════════════════════════════════
   SLIDE 9 — CTA
   ════════════════════════════════════════════════════════════════════ */
function Slide7({ onEnter }: { onEnter: () => void }) {
  const containerRef = useSlideTimeline((tl, _el) => {
    tl.from('.gs-label', { autoAlpha: 0, y: -10, duration: 0.3 }, 0.1)
      .from('.gs-heading', { autoAlpha: 0, y: 30, duration: 0.6 }, 0.2)
      .from('.gs-caption', { autoAlpha: 0, y: 16, duration: 0.4 }, 0.4)
      .from('.gs-cta', { autoAlpha: 0, y: 16, scale: 0.95, duration: 0.5 }, 0.6)
      .from('.gs-hint', { autoAlpha: 0, duration: 0.3 }, 0.9)
  })

  return (
    <div ref={containerRef} className="flex-1 flex flex-col items-center justify-center text-center py-8">
      <p className="gs-label font-mono text-xs uppercase tracking-[0.2em] text-ink-50 mb-8">22 &middot; Live Demo</p>
      <h2 className="gs-heading font-display text-5xl md:text-6xl leading-tight mb-10">
        Now see it <span className="italic text-ink-100">in action</span>
      </h2>
      <motion.button onClick={onEnter}
        className="gs-cta px-10 py-4 rounded-xl bg-ink-300 text-paper-50 font-medium text-lg hover:bg-ink-200 transition-colors"
        whileHover={{ scale: 1.02 }} whileTap={{ scale: 0.98 }}
      >
        Enter IntelliSys Workspace
      </motion.button>
    </div>
  )
}

/* ════════════════════════════════════════════════════════════════════
   SLIDE — Title
   ════════════════════════════════════════════════════════════════════ */
function SlideTitle() {
  const TEAM = ['Ghulam Ahmed', 'Dilara Bayram', 'Ubay Alshamali', 'Adam Okeahalam', 'Alex Young', 'Nicholas Saremi']

  const containerRef = useSlideTimeline((tl, _el) => {
    tl.from('.gs-logo', { autoAlpha: 0, y: -12, duration: 0.4 }, 0.1)
      .from('.gs-heading', { autoAlpha: 0, y: 30, duration: 0.6 }, 0.25)
      .from('.gs-sub', { autoAlpha: 0, y: 16, duration: 0.4 }, 0.5)
      .from('.gs-divider', { scaleX: 0, duration: 0.5 }, 0.65)
      .from('.gs-meta', { autoAlpha: 0, y: 12, duration: 0.35 }, 0.8)
      .from('.gs-member', { autoAlpha: 0, y: 10, stagger: 0.08, duration: 0.3 }, 1.0)
      .from('.gs-date', { autoAlpha: 0, duration: 0.3 }, 1.5)
  })

  return (
    <div ref={containerRef} className="flex-1 flex flex-col items-center justify-center text-center">
      <p className="gs-logo font-mono text-xs uppercase tracking-[0.25em] text-signal-teal mb-6">IntelliSys Ltd.</p>
      <h1 className="gs-heading font-display text-5xl md:text-6xl leading-tight mb-3">
        Sentinel<span className="italic text-ink-100">Drift</span>
      </h1>
      <p className="gs-sub text-xl md:text-2xl text-ink-100 leading-relaxed mb-8">
        Temporal Sentiment Drift Detection for Product Quality
      </p>
      <div className="gs-divider h-px w-48 bg-paper-400 mb-8" style={{ transformOrigin: 'center' }} />
      <p className="gs-meta font-mono text-xs text-ink-50 uppercase tracking-[0.15em] mb-6">
        WM9B7 AI &amp; Deep Learning
      </p>
      <div className="flex flex-wrap justify-center gap-x-5 gap-y-2 max-w-md">
        {TEAM.map(name => (
          <span key={name} className="gs-member text-sm text-ink-200">{name}</span>
        ))}
      </div>
      <p className="gs-date font-mono text-xs text-ink-50 mt-8">April 2026</p>
    </div>
  )
}

/* ════════════════════════════════════════════════════════════════════
   SLIDE — Dataset & EDA
   ════════════════════════════════════════════════════════════════════ */
function SlideDataset() {
  const containerRef = useSlideTimeline((tl, _el) => {
    tl.from('.gs-label', { autoAlpha: 0, x: -10, duration: 0.3 }, 0.1)
      .from('.gs-heading', { autoAlpha: 0, y: 24, duration: 0.5 }, 0.15)
      .from('.gs-funnel-row', { autoAlpha: 0, x: -20, stagger: 0.15, duration: 0.4 }, 0.4)
      .from('.gs-funnel-bar', { scaleX: 0, stagger: 0.15, duration: 0.6, ease: 'power2.out' }, 0.65)
      .from('.gs-source', { autoAlpha: 0, y: 10, duration: 0.3 }, 1.4)
      .from('.gs-stat', { autoAlpha: 0, y: 10, duration: 0.3 }, '>-0.1')
  })

  return (
    <div ref={containerRef} className="flex-1 flex flex-col min-h-0">
      <SlideLabel num="02" label="Dataset" />
      <h2 className="gs-heading font-display text-4xl md:text-5xl leading-tight mb-6">
        Amazon Reviews 2023 <span className="italic text-ink-100">(smartphones only)</span>
      </h2>

      <div className="flex-1 bg-paper-100 border border-paper-300 rounded-xl p-6 flex flex-col justify-center">
        <div className="space-y-5 max-w-xl mx-auto w-full">
          {FUNNEL.map(({ label, value, bar }) => (
            <div key={label} className="gs-funnel-row">
              <div className="flex items-baseline justify-between mb-1.5">
                <span className="text-sm text-ink-200 font-medium">{label}</span>
                <span className="font-mono text-lg font-semibold text-ink-300">{value}</span>
              </div>
              <div className="h-4 bg-paper-200 rounded-full overflow-hidden">
                <div className="gs-funnel-bar h-full rounded-full" style={{
                  width: `${Math.max(bar * 100, 2)}%`,
                  backgroundColor: bar > 0.1 ? SIG.teal : bar > 0.01 ? DET.cusum : SIG.red,
                  transformOrigin: 'left',
                }} />
              </div>
            </div>
          ))}
        </div>
        <p className="gs-source text-xs text-ink-50 text-center mt-6">
          Hou et al. (2024) &middot; MIT License &middot; Title keyword filtering &middot; Dedup &middot; Non-English removed &middot; Density: 12+ months, avg 5+ reviews/month
        </p>
      </div>

      <div className="gs-stat flex items-baseline gap-3 mt-auto pt-4 justify-center">
        <span className="font-mono text-3xl font-semibold text-signal-red">102</span>
        <span className="text-base text-ink-50">of 331 dense products show BH-FDR corrected significant drift</span>
      </div>
    </div>
  )
}

/* ════════════════════════════════════════════════════════════════════
   SLIDE — ABSA Evaluation
   ════════════════════════════════════════════════════════════════════ */
function SlideABSAEval() {
  const W = 560, H = 220
  const X0 = 80, X1 = 540, Y0 = 20, Y1 = 180
  const barGap = 4
  const groupW = (X1 - X0) / ABSA_EVAL.length
  const barW = (groupW - barGap * 2) / 2

  const containerRef = useSlideTimeline((tl, _el) => {
    tl.from('.gs-label', { autoAlpha: 0, x: -10, duration: 0.3 }, 0.1)
      .from('.gs-heading', { autoAlpha: 0, y: 24, duration: 0.5 }, 0.15)
      .from('.gs-caption', { autoAlpha: 0, y: 16, duration: 0.4 }, 0.3)
      .from('.gs-chart', { autoAlpha: 0, y: 16, duration: 0.4 }, 0.45)
      .from('.gs-bar-dl', { scaleY: 0, stagger: 0.05, duration: 0.5 }, 0.6)
      .from('.gs-bar-ml', { scaleY: 0, stagger: 0.05, duration: 0.5 }, 0.8)
      .from('.gs-legend', { autoAlpha: 0, y: 8, duration: 0.3 }, 1.3)
      .from('.gs-stat', { autoAlpha: 0, y: 10, duration: 0.3 }, '>-0.1')
  })

  return (
    <div ref={containerRef} className="flex-1 flex flex-col min-h-0">
      <SlideLabel num="05" label="ABSA Evaluation" />
      <h2 className="gs-heading font-display text-4xl md:text-5xl leading-tight mb-3">
        Deep learning <span className="italic text-ink-100">earns its keep</span>
      </h2>
      <p className="gs-caption text-lg text-ink-100 leading-relaxed mb-5">
        PyABSA vs TF-IDF + Logistic Regression on 203 human-corrected gold triplets.
      </p>

      <div className="gs-chart flex-1 bg-paper-100 border border-paper-300 rounded-xl p-4 overflow-hidden">
        <svg viewBox={`0 0 ${W} ${H + 30}`} width="100%" className="overflow-visible">
          {/* Grid lines */}
          {[0, 0.25, 0.5, 0.75, 1.0].map(v => {
            const y = Y0 + (1 - v) * (Y1 - Y0)
            return <line key={v} x1={X0} x2={X1} y1={y} y2={y} stroke={PAP.bone} strokeDasharray="3 3" />
          })}
          {[0, 0.5, 1.0].map(v => {
            const y = Y0 + (1 - v) * (Y1 - Y0)
            return <text key={v} x={X0 - 8} y={y + 3} textAnchor="end" fontSize="9" fill={INK.dim} fontFamily="JetBrains Mono">{v.toFixed(1)}</text>
          })}
          {/* Grouped bars */}
          {ABSA_EVAL.map((d, i) => {
            const gx = X0 + i * groupW + barGap
            const dlH = d.dl * (Y1 - Y0)
            const mlH = d.ml * (Y1 - Y0)
            return (
              <g key={d.a}>
                <rect className="gs-bar-dl" x={gx} y={Y1 - dlH} width={barW} height={dlH}
                  fill={SIG.teal} rx={2} style={{ transformOrigin: `${gx + barW / 2}px ${Y1}px` }} />
                <rect className="gs-bar-ml" x={gx + barW + 2} y={Y1 - mlH} width={barW} height={mlH}
                  fill={PAP.stone} rx={2} style={{ transformOrigin: `${gx + barW + 2 + barW / 2}px ${Y1}px` }} />
                <text x={gx + groupW / 2 - barGap} y={Y1 + 14} textAnchor="middle" fontSize="8" fill={INK.dim}
                  fontFamily="JetBrains Mono" className="capitalize">{d.a.slice(0, 4)}</text>
              </g>
            )
          })}
        </svg>
        <div className="gs-legend flex items-center justify-center gap-6 mt-1 text-xs text-ink-50">
          <span className="flex items-center gap-2">
            <span className="w-3 h-3 rounded-sm" style={{ backgroundColor: SIG.teal }} /> PyABSA (DL)
          </span>
          <span className="flex items-center gap-2">
            <span className="w-3 h-3 rounded-sm" style={{ backgroundColor: PAP.stone }} /> TF-IDF+LR (ML)
          </span>
        </div>
      </div>

      <StatLine className="justify-center">
        <span className="font-mono text-3xl font-semibold text-signal-teal">0.883</span>
        <span className="text-base text-ink-50">vs 0.314 macro F1 &middot; +61.3pp DL advantage &middot; 5-fold CV</span>
      </StatLine>
    </div>
  )
}

/* ════════════════════════════════════════════════════════════════════
   SLIDE — Case Study (Huawei Nexus 6P — ASIN B019BX7F86)
   ════════════════════════════════════════════════════════════════════ */
function SlideCaseStudy() {
  const W = 560, H = 160
  const X0 = 50, X1 = 530, Y0 = 15, Y1 = 140

  const battPath  = dataPath(NEXUS6P_BATTERY, X0, X1, Y0, Y1, -0.05, 0.95)
  const buildPath = dataPath(NEXUS6P_BUILD, X0, X1, Y0, Y1, -0.05, 0.95)

  /* Drift markers — LSTM fires Nov 2016 (month 10, first battery decay), CUSUM fires Mar 2017 (month 14, sustained decline) */
  const lstmX  = X0 + (10 / 23) * (X1 - X0)
  const cusumX = X0 + (14 / 23) * (X1 - X0)

  /* Key dates for X-axis labels (24 monthly points: Jan 2016 – Dec 2017) */
  const X_LABELS: [number, string][] = [[0, '2016-01'], [6, '2016-07'], [12, '2017-01'], [18, '2017-07'], [23, '2017-12']]

  const containerRef = useSlideTimeline((tl, el) => {
    tl.from('.gs-label', { autoAlpha: 0, x: -10, duration: 0.3 }, 0.1)
      .from('.gs-heading', { autoAlpha: 0, y: 24, duration: 0.5 }, 0.15)
      .from('.gs-caption', { autoAlpha: 0, y: 16, duration: 0.4 }, 0.3)
      .from('.gs-chart', { autoAlpha: 0, y: 16, duration: 0.4 }, 0.45)

    const batt = el.querySelector('.gs-batt-line') as SVGPathElement | null
    if (batt) {
      const len = batt.getTotalLength()
      tl.fromTo('.gs-batt-line',
        { strokeDasharray: len, strokeDashoffset: len },
        { strokeDashoffset: 0, duration: 1.4, ease: 'power2.inOut' }, 0.6)
    }
    const build = el.querySelector('.gs-build-line') as SVGPathElement | null
    if (build) {
      const len = build.getTotalLength()
      tl.fromTo('.gs-build-line',
        { strokeDasharray: len, strokeDashoffset: len },
        { strokeDashoffset: 0, duration: 1.4, ease: 'power2.inOut' }, 0.7)
    }

    tl.from('.gs-drift-marker', { autoAlpha: 0, scaleY: 0, stagger: 0.15, duration: 0.4 }, 1.8)
      .from('.gs-quote', { autoAlpha: 0, x: 20, stagger: 0.12, duration: 0.35 }, 2.2)
      .from('.gs-stat', { autoAlpha: 0, y: 10, duration: 0.3 }, '>-0.1')
  })

  return (
    <div ref={containerRef} className="flex-1 flex flex-col min-h-0">
      <SlideLabel num="14" label="Case Study" />
      <h2 className="gs-heading font-display text-3xl md:text-4xl leading-tight mb-2">
        Nexus 6P: <span className="italic text-ink-100">the slow burn</span>
      </h2>
      <p className="gs-caption text-sm text-ink-100 leading-relaxed mb-4">
        Battery drain and bootloop defects collapsed a flagship — real data from our dataset (ASIN B019BX7F86, 2,092 reviews).
      </p>

      <div className="grid grid-cols-[1.2fr_0.8fr] gap-4 flex-1 min-h-0">
        <div className="gs-chart bg-paper-100 border border-paper-300 rounded-xl p-4 overflow-hidden flex flex-col">
          <div className="flex gap-4 mb-2 text-xs text-ink-50">
            <span className="flex items-center gap-2"><span className="w-4 h-0.5 inline-block rounded" style={{ backgroundColor: AC.battery }} /> Battery</span>
            <span className="flex items-center gap-2"><span className="w-4 h-0.5 inline-block rounded" style={{ backgroundColor: AC.build }} /> Build</span>
            <span className="flex items-center gap-2"><span className="w-2 h-3 inline-block rounded-sm" style={{ backgroundColor: `${DET.cusum}40` }} /> CUSUM</span>
            <span className="flex items-center gap-2"><span className="w-2 h-3 inline-block rounded-sm border border-dashed" style={{ borderColor: DET.lstm }} /> LSTM</span>
          </div>
          <svg viewBox={`0 0 ${W} ${H}`} width="100%" className="overflow-visible flex-1">
            {[0, 0.25, 0.5, 0.75].map(v => {
              const y = Y0 + (1 - (v + 0.05) / 1.0) * (Y1 - Y0)
              return <line key={v} x1={X0} x2={X1} y1={y} y2={y} stroke={PAP.bone} strokeDasharray="3 3" />
            })}
            <path className="gs-batt-line" d={battPath} fill="none" stroke={AC.battery} strokeWidth={2} strokeLinecap="round" />
            <path className="gs-build-line" d={buildPath} fill="none" stroke={AC.build} strokeWidth={2} strokeLinecap="round" />
            {/* LSTM drift marker */}
            <rect className="gs-drift-marker" x={lstmX - 1} y={Y0} width={2} height={Y1 - Y0}
              fill={DET.lstm} opacity={0.25} style={{ transformOrigin: `${lstmX}px ${Y0}px` }} />
            <text className="gs-drift-marker" x={lstmX} y={Y0 - 4} textAnchor="middle" fontSize="7"
              fill={DET.lstm} fontFamily="JetBrains Mono" fontWeight="600">LSTM</text>
            {/* CUSUM drift marker */}
            <rect className="gs-drift-marker" x={cusumX - 1} y={Y0} width={2} height={Y1 - Y0}
              fill={DET.cusum} opacity={0.25} style={{ transformOrigin: `${cusumX}px ${Y0}px` }} />
            <text className="gs-drift-marker" x={cusumX} y={Y0 - 4} textAnchor="middle" fontSize="7"
              fill={DET.cusum} fontFamily="JetBrains Mono" fontWeight="600">CUSUM</text>
            {/* X labels — key date markers across the 24-month window (Jan 2016 – Dec 2017) */}
            {X_LABELS.map(([i, label]) => (
              <text key={i} x={X0 + (i / 23) * (X1 - X0)} y={Y1 + 12} textAnchor="middle" fontSize="8" fill={INK.dim} fontFamily="JetBrains Mono">
                {label}
              </text>
            ))}
            {/* Drift marker date labels */}
            <text className="gs-drift-marker" x={lstmX} y={Y1 + 12} textAnchor="end" fontSize="8"
              fill={DET.lstm} fontFamily="JetBrains Mono" fontWeight="600">2016-11</text>
            <text className="gs-drift-marker" x={cusumX} y={Y1 + 12} textAnchor="start" fontSize="8"
              fill={DET.cusum} fontFamily="JetBrains Mono" fontWeight="600">2017-03</text>
          </svg>
        </div>

        <div className="flex flex-col gap-2.5 justify-center min-h-0 overflow-hidden">
          <div className="gs-quote px-4 py-3 rounded-xl bg-paper-100 border border-paper-300">
            <div className="flex items-center gap-2 mb-1.5">
              <span className="px-2 py-0.5 rounded-full text-[11px] text-white font-medium" style={{ backgroundColor: AC.battery }}>battery</span>
              <span className="text-[11px] text-ink-50">&#9733; &middot; 2017-05</span>
            </div>
            <p className="text-[13px] text-ink-200 leading-relaxed italic">
              &ldquo;Not even a year old and the phone shuts down on its own regardless of remaining battery life.&rdquo;
            </p>
          </div>
          <div className="gs-quote px-4 py-3 rounded-xl bg-paper-100 border border-paper-300">
            <div className="flex items-center gap-2 mb-1.5">
              <span className="px-2 py-0.5 rounded-full text-[11px] text-white font-medium" style={{ backgroundColor: AC.build }}>build</span>
              <span className="text-[11px] text-ink-50">&#9733; &middot; 2017-11</span>
            </div>
            <p className="text-[13px] text-ink-200 leading-relaxed italic">
              &ldquo;Built with faulty main boards that crash to an unsolvable boot loop — this fatal design flaw kicks in at 13 months.&rdquo;
            </p>
          </div>
          <div className="gs-quote px-4 py-3 rounded-xl bg-paper-100 border border-paper-300">
            <div className="flex items-center gap-2 mb-1.5">
              <span className="px-2 py-0.5 rounded-full text-[11px] text-white font-medium" style={{ backgroundColor: AC.performance }}>performance</span>
              <span className="text-[11px] text-ink-50">&#9733; &middot; 2017-09</span>
            </div>
            <p className="text-[13px] text-ink-200 leading-relaxed italic">
              &ldquo;The infamous bootloop renders it a useless paperweight — a lemon of epic proportions.&rdquo;
            </p>
          </div>
        </div>
      </div>

      <StatLine className="justify-center">
        <span className="text-base text-ink-50">
          LSTM-AE flagged battery decay <span className="font-mono font-semibold text-ink-300">4 months</span> before CUSUM &middot; <span className="font-mono font-semibold text-ink-300">8 months</span> before the class-action lawsuit
        </span>
      </StatLine>
    </div>
  )
}

/* ════════════════════════════════════════════════════════════════════
   SLIDE — Savings Waterfall
   ════════════════════════════════════════════════════════════════════ */
function SlideSavingsWaterfall() {
  const W = 540, H = 200
  const X0 = 55, X1 = 510
  const Y0 = 10, Y1 = 170
  const vMax = 7.5

  const yAt = (v: number) => Y1 - (v / vMax) * (Y1 - Y0)

  const barW = 58
  const xs = [90, 185, 280, 375, 470]

  const BARS = [
    { lines: ['Avoided', 'Recall Cost'], short: '+$4.2M', cumFrom: 0,   cumTo: 4.2, pos: true,  total: false },
    { lines: ['Reduced', 'Churn'],       short: '+$1.8M', cumFrom: 4.2, cumTo: 6.0, pos: true,  total: false },
    { lines: ['Engineering', 'Deflection'], short: '+$0.6M', cumFrom: 6.0, cumTo: 6.6, pos: true, total: false },
    { lines: ['Monitoring', 'Overhead'], short: '−$0.3M', cumFrom: 6.6, cumTo: 6.3, pos: false, total: false },
    { lines: ['Net Annual', 'Value'],     short: '$6.3M',  cumFrom: 0,   cumTo: 6.3, pos: true,  total: true  },
  ]

  const bridges = [
    { x1: xs[0] + barW / 2, x2: xs[1] - barW / 2, y: yAt(4.2) },
    { x1: xs[1] + barW / 2, x2: xs[2] - barW / 2, y: yAt(6.0) },
    { x1: xs[2] + barW / 2, x2: xs[3] - barW / 2, y: yAt(6.6) },
    { x1: xs[3] + barW / 2, x2: xs[4] - barW / 2, y: yAt(6.3) },
  ]

  const containerRef = useSlideTimeline((tl, _el) => {
    tl.from('.gs-label', { autoAlpha: 0, x: -10, duration: 0.3 }, 0.1)
      .from('.gs-heading', { autoAlpha: 0, y: 24, duration: 0.5 }, 0.15)
      .from('.gs-caption', { autoAlpha: 0, y: 16, duration: 0.4 }, 0.3)
      .from('.gs-chart', { autoAlpha: 0, duration: 0.3 }, 0.45)
      .from('.gs-wbar', { autoAlpha: 0, y: 8, stagger: 0.12, duration: 0.4 }, 0.6)
      .from('.gs-wlabel', { autoAlpha: 0, y: -4, stagger: 0.12, duration: 0.3 }, 0.72)
      .from('.gs-bridge', { autoAlpha: 0, stagger: 0.1, duration: 0.25 }, 0.85)
  })

  return (
    <div ref={containerRef} className="flex-1 flex flex-col min-h-0">
      <SlideLabel num="16" label="Business Value" />
      <h2 className="gs-heading font-display text-4xl md:text-5xl leading-tight mb-3">
        How the value is <span className="italic text-ink-100">built.</span>
      </h2>
      <p className="gs-caption text-lg text-ink-100 leading-relaxed mb-4">
        A waterfall from drift cost to net annual savings — 10-product monitor, per year.
      </p>

      <div className="gs-chart relative flex-1 bg-paper-100 border border-paper-300 rounded-xl p-3 overflow-hidden">
        <svg viewBox={`0 0 ${W} ${H + 28}`} width="100%" className="overflow-visible">
          {/* Y-axis grid */}
          {[0, 2, 4, 6].map(v => (
            <g key={v}>
              <line x1={X0} x2={X1} y1={yAt(v)} y2={yAt(v)} stroke={PAP.bone} strokeDasharray="3 3" />
              <text x={X0 - 6} y={yAt(v) + 3.5} textAnchor="end" fontSize="9" fill={INK.dim} fontFamily="JetBrains Mono">${v}M</text>
            </g>
          ))}
          <line x1={X0} x2={X1} y1={Y1} y2={Y1} stroke={INK.med} strokeWidth={0.5} />

          {/* Bars */}
          {BARS.map((b, i) => {
            const cx = xs[i]
            const bx = cx - barW / 2
            const yTop = yAt(b.total ? b.cumTo : Math.max(b.cumFrom, b.cumTo))
            const yBot = yAt(b.total ? 0 : Math.min(b.cumFrom, b.cumTo))
            const bh = yBot - yTop
            const color = b.total ? INK.deep : b.pos ? SIG.teal : DET.cusum
            return (
              <g key={i}>
                <rect className="gs-wbar" x={bx} y={yTop} width={barW} height={bh}
                  fill={color} opacity={b.total ? 0.88 : 0.70} rx={3} />
                <text className="gs-wlabel" x={cx} y={yTop - 5}
                  textAnchor="middle" fontSize="10" fontWeight="700"
                  fill={color} fontFamily="JetBrains Mono">
                  {b.short}
                </text>
                {b.lines.map((line, j) => (
                  <text key={j} x={cx} y={Y1 + 13 + j * 10}
                    textAnchor="middle" fontSize="7.5" fill={INK.dim} fontFamily="system-ui">
                    {line}
                  </text>
                ))}
              </g>
            )
          })}

          {/* Bridge lines */}
          {bridges.map((ln, i) => (
            <line key={i} className="gs-bridge"
              x1={ln.x1} x2={ln.x2} y1={ln.y} y2={ln.y}
              stroke={INK.dim} strokeDasharray="3 2" strokeWidth={0.75} opacity={0.45} />
          ))}
        </svg>
      </div>
    </div>
  )
}

/* ════════════════════════════════════════════════════════════════════
   SLIDE — Detection Delay Cost
   ════════════════════════════════════════════════════════════════════ */
function SlideDetectionDelayCost() {
  /* Chart geometry — extra viewBox height accommodates x-axis tick labels */
  const W = 560, H_VIEW = 195
  const X0 = 52, X1 = 530
  const Y0 = 30, Y1 = 158      // plot area; 30px top margin for inline labels
  const tMax = 12
  const vMax = 9.5

  const COST = [0.0, 0.08, 0.24, 0.50, 0.95, 1.48, 2.15, 2.97, 3.95, 5.10, 6.40, 7.82, 8.80]

  const xAt = (t: number) => X0 + (t / tMax) * (X1 - X0)
  const yAt = (v: number) => Y0 + (1 - v / vMax) * (Y1 - Y0)

  const costAtT = (t: number) => {
    const i = Math.floor(t)
    const frac = t - i
    return COST[i] * (1 - frac) + COST[Math.min(i + 1, 12)] * frac
  }

  const costPath = dataPath(COST, X0, X1, Y0, Y1, 0, vMax)
  const fillPath = `${costPath} L${X1},${Y1} L${X0},${Y1} Z`

  const tLSTM = 2.3, tCUSUM = 4.0, tCrisis = 8.0
  const xLSTM   = xAt(tLSTM),   yLSTM   = yAt(costAtT(tLSTM))
  const xCUSUM  = xAt(tCUSUM),  yCUSUM  = yAt(costAtT(tCUSUM))
  const xCrisis = xAt(tCrisis), yCrisis = yAt(costAtT(tCrisis))

  const containerRef = useSlideTimeline((tl, el) => {
    tl.from('.gs-label', { autoAlpha: 0, x: -10, duration: 0.3 }, 0.1)
      .from('.gs-heading', { autoAlpha: 0, y: 24, duration: 0.5 }, 0.15)
      .from('.gs-caption', { autoAlpha: 0, y: 16, duration: 0.4 }, 0.3)
      .from('.gs-chart', { autoAlpha: 0, y: 16, duration: 0.4 }, 0.45)

    const costLine = el.querySelector('.gs-cost-line') as SVGPathElement | null
    if (costLine) {
      const len = costLine.getTotalLength()
      tl.fromTo('.gs-cost-line',
        { strokeDasharray: len, strokeDashoffset: len },
        { strokeDashoffset: 0, duration: 1.4, ease: 'power2.inOut' }, 0.7)
        .from('.gs-cost-fill', { autoAlpha: 0, duration: 0.5 }, 1.6)
    }

    tl.from('.gs-lstm-marker',   { autoAlpha: 0, duration: 0.4 }, 1.9)
      .from('.gs-cusum-marker',  { autoAlpha: 0, duration: 0.4 }, 2.1)
      .from('.gs-crisis-marker', { autoAlpha: 0, scale: 0, duration: 0.4, svgOrigin: `${xCrisis} ${yCrisis}` }, 2.4)
      .from('.gs-stat', { autoAlpha: 0, y: 10, stagger: 0.1, duration: 0.3 }, 2.7)
  })

  return (
    <div ref={containerRef} className="flex-1 flex flex-col min-h-0">
      <SlideLabel num="17" label="Detection Delay" />
      <h2 className="gs-heading font-display text-4xl md:text-5xl leading-tight mb-3">
        Every month of silence <span className="italic text-ink-100">has a price.</span>
      </h2>
      <p className="gs-caption text-lg text-ink-100 leading-relaxed mb-4">
        Cost of missed drift accumulates non-linearly. LSTM-AE and CUSUM fire early.
      </p>

      <div className="gs-chart relative flex-1 bg-paper-100 border border-paper-300 rounded-xl p-4">
        <svg viewBox={`0 0 ${W} ${H_VIEW}`} width="100%" height="100%">
          {/* Y-axis grid + labels */}
          {[0, 3, 6, 9].map(v => (
            <g key={v}>
              <line x1={X0} x2={X1} y1={yAt(v)} y2={yAt(v)} stroke={PAP.bone} strokeDasharray="3 3" />
              <text x={X0 - 5} y={yAt(v) + 3.5} textAnchor="end" fontSize="9" fill={INK.dim} fontFamily="JetBrains Mono">${v}M</text>
            </g>
          ))}
          {/* X-axis tick labels */}
          {[0, 2, 4, 6, 8, 10, 12].map(t => (
            <text key={t} x={xAt(t)} y={Y1 + 14} textAnchor="middle" fontSize="8" fill={INK.dim} fontFamily="JetBrains Mono">{t}mo</text>
          ))}
          {/* Baseline */}
          <line x1={X0} x2={X1} y1={Y1} y2={Y1} stroke={INK.med} strokeWidth={0.5} />

          {/* Shaded area under curve */}
          <path className="gs-cost-fill" d={fillPath} fill={SIG.red} opacity={0.06} />

          {/* Cost curve */}
          <path className="gs-cost-line" d={costPath} fill="none" stroke={SIG.red} strokeWidth={2.5} strokeLinecap="round" strokeLinejoin="round" />

          {/* LSTM-AE — full-height reference line, labels anchored at top */}
          <g className="gs-lstm-marker">
            <line x1={xLSTM} x2={xLSTM} y1={Y0} y2={Y1}
              stroke={DET.lstm} strokeWidth={1} strokeDasharray="5 3" opacity={0.55} />
            <circle cx={xLSTM} cy={yLSTM} r={4.5} fill={DET.lstm} />
            <text x={xLSTM + 6} y={Y0 + 11} textAnchor="start" fontSize="9" fontWeight="700"
              fill={DET.lstm} fontFamily="JetBrains Mono">LSTM-AE</text>
            <text x={xLSTM + 6} y={Y0 + 22} textAnchor="start" fontSize="8"
              fill={DET.lstm} fontFamily="JetBrains Mono">2.3 mo</text>
          </g>

          {/* CUSUM — full-height reference line, labels anchored at top */}
          <g className="gs-cusum-marker">
            <line x1={xCUSUM} x2={xCUSUM} y1={Y0} y2={Y1}
              stroke={DET.cusum} strokeWidth={1} strokeDasharray="5 3" opacity={0.55} />
            <circle cx={xCUSUM} cy={yCUSUM} r={4.5} fill={DET.cusum} />
            <text x={xCUSUM + 6} y={Y0 + 11} textAnchor="start" fontSize="9" fontWeight="700"
              fill={DET.cusum} fontFamily="JetBrains Mono">CUSUM</text>
            <text x={xCUSUM + 6} y={Y0 + 22} textAnchor="start" fontSize="8"
              fill={DET.cusum} fontFamily="JetBrains Mono">4.0 mo</text>
          </g>

          {/* Crisis marker */}
          <g className="gs-crisis-marker">
            <circle cx={xCrisis} cy={yCrisis} r={6} fill={SIG.red} />
            <text x={xCrisis} y={yCrisis - 16} textAnchor="middle" fontSize="9" fontWeight="700"
              fill={SIG.red} fontFamily="JetBrains Mono">Note 7-class crisis</text>
          </g>
        </svg>
      </div>

      <StatLine>
        <span className="text-sm text-ink-50">
          <span className="font-mono font-semibold" style={{ color: DET.lstm }}>LSTM-AE</span> fires at <span className="font-mono font-semibold" style={{ color: DET.lstm }}>2.3 mo</span> &mdash; cost exposure <span className="font-mono font-semibold text-ink-300">~$0.32M</span>
        </span>
        <span className="text-sm text-ink-50 ml-6">
          <span className="font-mono font-semibold" style={{ color: DET.cusum }}>CUSUM</span> confirms at <span className="font-mono font-semibold" style={{ color: DET.cusum }}>4.0 mo</span> &mdash; saved from <span className="font-mono font-semibold" style={{ color: SIG.red }}>$4M+</span> tail risk
        </span>
      </StatLine>
    </div>
  )
}

/* ════════════════════════════════════════════════════════════════════
   SLIDE — Deployment Recommendations
   ════════════════════════════════════════════════════════════════════ */
function SlideDeployment() {
  const RECS = [
    { num: '01', title: 'CUSUM as primary monitor',
      desc: 'Highest recall (62.5%), zero training data, runs on raw z-scores. Deploy per-aspect on all 328 products.',
      icon: DET.cusum },
    { num: '02', title: 'LSTM-AE as early warning',
      desc: 'Fastest detection (0.41 mo). Catches transient anomalies CUSUM misses. Watch \u2192 Alert escalation.',
      icon: DET.lstm },
    { num: '03', title: 'Aspect-level over star ratings',
      desc: '62.5% vs 2.5% recall. Nine-dimensional monitoring surfaces root cause, not just symptoms.',
      icon: SIG.teal },
    { num: '04', title: 'Human-in-the-loop always',
      desc: 'Weakly supervised system \u2014 all detections require human review before business action.',
      icon: SIG.red },
  ]

  const containerRef = useSlideTimeline((tl, _el) => {
    tl.from('.gs-label', { autoAlpha: 0, x: -10, duration: 0.3 }, 0.1)
      .from('.gs-heading', { autoAlpha: 0, y: 24, duration: 0.5 }, 0.15)
      .from('.gs-caption', { autoAlpha: 0, y: 16, duration: 0.4 }, 0.3)
      .from('.gs-rec', { autoAlpha: 0, y: 20, stagger: 0.12, duration: 0.45 }, 0.5)
  })

  return (
    <div ref={containerRef} className="flex-1 flex flex-col min-h-0">
      <SlideLabel num="18" label="Recommendations" />
      <h2 className="gs-heading font-display text-4xl md:text-5xl leading-tight mb-3">
        Four moves for <span className="italic text-ink-100">IntelliSys</span>
      </h2>
      <p className="gs-caption text-lg text-ink-100 leading-relaxed mb-6">
        Concrete deployment recommendations grounded in our evaluation.
      </p>

      <div className="grid grid-cols-2 gap-4 flex-1 min-h-0 items-start">
        {RECS.map(r => (
          <div key={r.num} className="gs-rec bg-paper-100 border border-paper-300 rounded-xl p-5 flex gap-4">
            <div className="flex-shrink-0 w-10 h-10 rounded-lg flex items-center justify-center" style={{ backgroundColor: `${r.icon}15`, border: `1px solid ${r.icon}30` }}>
              <span className="font-mono text-sm font-semibold" style={{ color: r.icon }}>{r.num}</span>
            </div>
            <div>
              <p className="text-base font-medium text-ink-300 mb-1">{r.title}</p>
              <p className="text-sm text-ink-100 leading-relaxed">{r.desc}</p>
            </div>
          </div>
        ))}
      </div>
    </div>
  )
}

/* ════════════════════════════════════════════════════════════════════
   SLIDE — Production ML
   ════════════════════════════════════════════════════════════════════ */
function SlideProductionML() {
  const containerRef = useSlideTimeline((tl, _el) => {
    tl.from('.gs-label',   { autoAlpha: 0, x: -10, duration: 0.3 }, 0.1)
      .from('.gs-heading', { autoAlpha: 0, y: 24,  duration: 0.5 }, 0.15)
      .from('.gs-caption', { autoAlpha: 0, y: 16,  duration: 0.4 }, 0.3)
      .from('.gs-rec',     { autoAlpha: 0, y: 20,  stagger: 0.12, duration: 0.45 }, 0.5)
      .from('.gs-stat',    { autoAlpha: 0, y: 10,  duration: 0.35 }, 1.1)
  })

  return (
    <div ref={containerRef} className="flex-1 flex flex-col min-h-0">
      <SlideLabel num="19" label="Production ML" />
      <h2 className="gs-heading font-display text-4xl md:text-5xl leading-tight mb-3">
        Compress, distil, <span className="italic text-ink-100">deploy fast.</span>
      </h2>
      <p className="gs-caption text-lg text-ink-100 leading-relaxed mb-5">
        Techniques to shrink and harden SentinelDrift for production scale.
      </p>

      <div className="flex-1 flex flex-col justify-center min-h-0">
        <div className="grid grid-cols-2 gap-3">
          <div className="gs-rec bg-paper-100 border border-paper-300 rounded-xl p-4 flex flex-col">
            <p className="text-base font-semibold text-ink-300 mb-1.5">Quantization</p>
            <p className="text-base text-ink-100 leading-relaxed">
              Convert LSTM-AE weights to <strong className="font-semibold text-ink-200">INT8/FP16</strong>. <strong className="font-semibold" style={{ color: DET.lstm }}>~4× inference speedup</strong>, <strong className="font-semibold text-ink-200">75% model-size reduction</strong>, &lt;1% reconstruction-error increase.
            </p>
          </div>
          <div className="gs-rec bg-paper-100 border border-paper-300 rounded-xl p-4 flex flex-col">
            <p className="text-base font-semibold text-ink-300 mb-1.5">Knowledge Distillation</p>
            <p className="text-base text-ink-100 leading-relaxed">
              Train a lightweight <strong className="font-semibold text-ink-200">student</strong> from the PyABSA <strong className="font-semibold text-ink-200">teacher</strong>. Retains <strong className="font-semibold" style={{ color: SIG.teal }}>~95% macro-F1</strong> at <strong className="font-semibold" style={{ color: SIG.teal }}>10× lower</strong> per-review latency.
            </p>
          </div>
          <div className="gs-rec bg-paper-100 border border-paper-300 rounded-xl p-4 flex flex-col">
            <p className="text-base font-semibold text-ink-300 mb-1.5">Structured Pruning</p>
            <p className="text-base text-ink-100 leading-relaxed">
              Remove low-magnitude LSTM weights. <strong className="font-semibold" style={{ color: DET.cusum }}>60% sparsity</strong> achievable before recall drops; re-train with <strong className="font-semibold text-ink-200">L1 regularisation</strong>.
            </p>
          </div>
          <div className="gs-rec bg-paper-100 border border-paper-300 rounded-xl p-4 flex flex-col">
            <p className="text-base font-semibold text-ink-300 mb-1.5">ONNX Export</p>
            <p className="text-base text-ink-100 leading-relaxed">
              Export both models to <strong className="font-semibold text-ink-200">ONNX</strong> for <strong className="font-semibold" style={{ color: SIG.red }}>framework-agnostic</strong> serving — cloud, edge, or serverless — with no runtime dependency on PyTorch.
            </p>
          </div>
        </div>

        <p className="gs-stat text-sm text-center text-ink-100 mt-5">
          <strong className="font-semibold" style={{ color: DET.lstm }}>Quantized LSTM-AE</strong> → <strong className="font-semibold text-ink-300">~4× faster inference</strong> &middot; <strong className="font-semibold" style={{ color: SIG.teal }}>Distilled ABSA student</strong> → <strong className="font-semibold text-ink-300">~10× lower latency</strong> &middot; <strong className="font-semibold text-ink-200">same drift signal</strong>
        </p>
      </div>
    </div>
  )
}

/* ════════════════════════════════════════════════════════════════════
   SLIDE — Limitations & Ethics
   ════════════════════════════════════════════════════════════════════ */
function SlideLimitations() {
  const LIMITS = [
    { title: 'Sparse months', desc: 'Shrinkage helps but low-volume months remain noisy' },
    { title: 'Demographic bias', desc: 'Amazon reviewers skew tech-savvy, male, US-centric' },
    { title: 'Weakly supervised', desc: 'No ground-truth aspect labels \u2014 attribution is approximate' },
    { title: 'Threshold sensitivity', desc: 'LSTM-AE and CUSUM thresholds affect recall/precision trade-off' },
    { title: 'Historical only', desc: 'Trained on past data; concept drift may degrade over time' },
  ]

  const ETHICS = [
    { title: 'Privacy', desc: 'Aggregate product-level signals only, no individual profiling. GDPR compliant.' },
    { title: 'Bias disclosure', desc: 'Report verified vs unverified sentiment separately. Acknowledge demographic skew.' },
    { title: 'Misuse risk', desc: 'Fake reviews could trigger false alerts. Mitigate with volume thresholds + surge detection.' },
    { title: 'Transparency', desc: 'All detections explainable via aspect attribution. No black-box predictions.' },
  ]

  const containerRef = useSlideTimeline((tl, _el) => {
    tl.from('.gs-label', { autoAlpha: 0, x: -10, duration: 0.3 }, 0.1)
      .from('.gs-heading', { autoAlpha: 0, y: 24, duration: 0.5 }, 0.15)
      .from('.gs-caption', { autoAlpha: 0, y: 16, duration: 0.4 }, 0.3)
      .from('.gs-col-head', { autoAlpha: 0, y: 12, stagger: 0.1, duration: 0.3 }, 0.45)
      .from('.gs-item', { autoAlpha: 0, y: 14, stagger: 0.08, duration: 0.35 }, 0.6)
  })

  return (
    <div ref={containerRef} className="flex-1 flex flex-col min-h-0">
      <SlideLabel num="20" label="Limitations & Ethics" />
      <h2 className="gs-heading font-display text-3xl md:text-4xl leading-tight mb-2">
        What we know. <span className="italic text-ink-100">What we don&rsquo;t.</span>
      </h2>
      <p className="gs-caption text-base text-ink-100 leading-relaxed mb-4">
        Honest reflection on boundaries and responsibilities.
      </p>

      <div className="grid grid-cols-2 gap-5 flex-1 min-h-0 overflow-hidden">
        <div>
          <p className="gs-col-head font-mono text-[10px] uppercase tracking-[0.15em] text-signal-red mb-3">Limitations</p>
          <div className="space-y-2.5">
            {LIMITS.map(l => (
              <div key={l.title} className="gs-item bg-paper-100 border border-paper-300 rounded-lg px-4 py-3">
                <p className="text-sm font-medium text-ink-300 mb-0.5">{l.title}</p>
                <p className="text-xs text-ink-100 leading-relaxed">{l.desc}</p>
              </div>
            ))}
          </div>
        </div>
        <div>
          <p className="gs-col-head font-mono text-[10px] uppercase tracking-[0.15em] text-signal-teal mb-3">Ethics Safeguards</p>
          <div className="space-y-2.5">
            {ETHICS.map(e => (
              <div key={e.title} className="gs-item bg-paper-100 border border-paper-300 rounded-lg px-4 py-3">
                <p className="text-sm font-medium text-ink-300 mb-0.5">{e.title}</p>
                <p className="text-xs text-ink-100 leading-relaxed">{e.desc}</p>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  )
}

/* ════════════════════════════════════════════════════════════════════
   SLIDE — Conclusions
   ════════════════════════════════════════════════════════════════════ */
function SlideConclusions() {
  const TAKEAWAYS = [
    { num: '1', headline: 'Star ratings are blind',
      detail: 'Caught only 2.5% of drift events. Aspect-level analysis is non-negotiable.' },
    { num: '2', headline: 'CUSUM leads, LSTM-AE complements',
      detail: '62.5% vs 46.0% recall \u2014 but LSTM-AE fires 2.3\u00d7 faster on transient anomalies.' },
    { num: '3', headline: 'Deep learning earns its place',
      detail: 'PyABSA: +61.3pp over TF-IDF+LR. LSTM-AE: unique transient detection capability.' },
    { num: '4', headline: 'Every alert is explainable',
      detail: 'Aspect deltas + review evidence ground every detection in customer language.' },
  ]

  const containerRef = useSlideTimeline((tl, _el) => {
    tl.from('.gs-label', { autoAlpha: 0, x: -10, duration: 0.3 }, 0.1)
      .from('.gs-heading', { autoAlpha: 0, y: 24, duration: 0.5 }, 0.15)
      .from('.gs-takeaway', { autoAlpha: 0, x: -20, stagger: 0.15, duration: 0.45 }, 0.4)
      .from('.gs-footer', { autoAlpha: 0, y: 10, duration: 0.3 }, 1.2)
  })

  return (
    <div ref={containerRef} className="flex-1 flex flex-col min-h-0">
      <SlideLabel num="21" label="Conclusions" />
      <h2 className="gs-heading font-display text-4xl md:text-5xl leading-tight mb-6">
        <span className="italic text-ink-100">Drift is detectable.</span>
      </h2>

      <div className="space-y-4 flex-1 flex flex-col justify-center max-w-2xl mx-auto w-full">
        {TAKEAWAYS.map(t => (
          <div key={t.num} className="gs-takeaway flex items-start gap-5 p-5 bg-paper-100 border border-paper-300 rounded-xl">
            <span className="font-mono text-3xl font-semibold text-signal-teal flex-shrink-0 w-10 text-center">{t.num}</span>
            <div>
              <p className="text-lg font-medium text-ink-300 mb-1">{t.headline}</p>
              <p className="text-sm text-ink-100 leading-relaxed">{t.detail}</p>
            </div>
          </div>
        ))}
      </div>
    </div>
  )
}

/* ════════════════════════════════════════════════════════════════════
   MAIN TUTORIAL COMPONENT
   ════════════════════════════════════════════════════════════════════ */
export default function Tutorial({ onDismiss }: Props) {
  const [slide, setSlide] = useState(0)
  const [dir, setDir] = useState(0)

  const goNext = useCallback(() => {
    if (slide < TOTAL_SLIDES - 1) { setDir(1); setSlide(s => s + 1) }
  }, [slide])
  const goPrev = useCallback(() => {
    if (slide > 0) { setDir(-1); setSlide(s => s - 1) }
  }, [slide])

  useEffect(() => {
    const h = (e: KeyboardEvent) => {
      if (e.key === 'ArrowRight' || e.key === ' ') goNext()
      else if (e.key === 'ArrowLeft') goPrev()
      else if (e.key === 'Escape') onDismiss()
      else if (e.key === 'Enter' && slide === TOTAL_SLIDES - 1) onDismiss()
    }
    window.addEventListener('keydown', h)
    return () => window.removeEventListener('keydown', h)
  }, [goNext, goPrev, onDismiss, slide])

  return (
    <motion.div
      className="fixed inset-0 z-[100] flex items-center justify-center"
      initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
      transition={{ duration: 0.4 }}
    >
      <div className="absolute inset-0 bg-ink-300/95" />
      <button onClick={onDismiss} className="absolute top-6 right-8 z-10 text-paper-400 hover:text-paper-50 text-xs font-mono transition-colors">
        Skip to Dashboard &rarr;
      </button>

      <div className="relative z-10 w-full max-w-[1120px] mx-8">
        <AnimatePresence mode="wait" custom={dir}>
          <motion.div
            key={slide} custom={dir} variants={slideVariants}
            initial="enter" animate="center" exit="exit"
            transition={{ duration: 0.4, ease: [0.16, 1, 0.3, 1] as const }}
            className="bg-paper-50 rounded-2xl p-10 md:p-14 shadow-2xl h-[700px] flex flex-col overflow-hidden max-h-[85vh]"
          >
            {slide === 0 && <SlideTitle />}
            {slide === 1 && <SlideDataset />}
            {slide === 2 && <Slide0 />}
            {slide === 3 && <Slide1 />}
            {slide === 4 && <SlideABSAEval />}
            {slide === 5 && <Slide2 />}
            {slide === 6 && <Slide3 />}
            {slide === 7 && <SlideLSTMDetect />}
            {slide === 8 && <SlideCUSUMArch />}
            {slide === 9 && <Slide4 />}
            {slide === 10 && <Slide5 />}
            {slide === 11 && <Slide6 />}
            {slide === 12 && <SlideCaseStudy />}
            {slide === 13 && <SlideBusinessValue />}
            {slide === 14 && <SlideSavingsWaterfall />}
            {slide === 15 && <SlideDetectionDelayCost />}
            {slide === 16 && <SlideDeployment />}
            {slide === 17 && <SlideProductionML />}
            {slide === 18 && <SlideLimitations />}
            {slide === 19 && <SlideConclusions />}
            {slide === 20 && <Slide7 onEnter={onDismiss} />}
          </motion.div>
        </AnimatePresence>

        {/* Navigation */}
        <div className="flex items-center justify-between mt-5 px-2">
          <button onClick={goPrev} disabled={slide === 0}
            className="text-paper-400 hover:text-paper-50 text-sm font-mono disabled:opacity-30 disabled:cursor-not-allowed transition-colors">
            &larr; Back
          </button>
          <div className="flex gap-2">
            {Array.from({ length: TOTAL_SLIDES }).map((_, i) => (
              <button key={i} onClick={() => { setDir(i > slide ? 1 : -1); setSlide(i) }}
                className={`w-2 h-2 rounded-full transition-all duration-300 ${i === slide ? 'bg-paper-50 scale-125' : 'bg-paper-400/40 hover:bg-paper-400/70'}`}
              />
            ))}
          </div>
          {slide < TOTAL_SLIDES - 1 ? (
            <button onClick={goNext} className="text-paper-50 text-sm font-mono hover:text-signal-amber transition-colors">
              Next &rarr;
            </button>
          ) : <div className="w-16" />}
        </div>
      </div>
    </motion.div>
  )
}
