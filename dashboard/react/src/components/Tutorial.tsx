import { useState, useEffect, useCallback } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { useSlideTimeline } from '../hooks/useSlideTimeline'

interface Props { onDismiss: () => void }

const TOTAL_SLIDES = 8

/* ── colour map (mirrors tailwind.config) ─────────────────────────── */
const AC: Record<string, string> = {
  battery: '#C47D5C', camera: '#B5728A', display: '#A89070',
  software: '#5B86AB', build: '#8B7FB5', performance: '#6B8CA3',
  connectivity: '#C4A94D', audio: '#7C9EB2', charging: '#8BAA6E',
}
const SIG = { red: '#D4483B', teal: '#2D7D6F' }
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

const DETECTORS = [
  { m: 'CUSUM', r: 0.625, c: SIG.teal, active: true },
  { m: 'LSTM-AE', r: 0.46, c: SIG.red, active: true },
  { m: 'PELT', r: 0.225, c: PAP.stone, active: false },
  { m: 'Star Rating', r: 0.025, c: PAP.stone, active: false },
]

const DELTAS = [
  { a: 'connectivity', d: -0.90 }, { a: 'battery', d: -0.57 },
  { a: 'audio', d: -0.48 }, { a: 'performance', d: -0.37 }, { a: 'display', d: -0.26 },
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

function StatLine({ children }: { children: React.ReactNode }) {
  return (
    <div className="gs-stat flex items-baseline gap-3 mt-auto pt-4 border-t border-paper-300">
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
    <div ref={containerRef} className="flex-1 flex flex-col">
      <SlideLabel num="01" label="The Problem" />
      <h2 className="gs-heading font-display text-4xl md:text-5xl leading-tight mb-3">
        Same rating. <span className="italic text-ink-100">Different products.</span>
      </h2>
      <p className="gs-caption text-lg text-ink-100 max-w-xl leading-relaxed mb-6">
        Star ratings caught only 2.5% of drift events. Aspect-level analysis is essential.
      </p>

      <div className="grid grid-cols-2 gap-6 flex-1">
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

      <StatLine>
        <span className="font-mono text-3xl font-semibold text-signal-red">2.5%</span>
        <span className="text-base text-ink-50">drift detection rate with star ratings alone</span>
      </StatLine>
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
      .from('.gs-f1', { autoAlpha: 0, y: 10, duration: 0.4 }, '>-0.1')
      .from('.gs-stat', { autoAlpha: 0, y: 10, duration: 0.3 }, '>-0.1')
  })

  return (
    <div ref={containerRef} className="flex-1 flex flex-col">
      <SlideLabel num="02" label="ABSA" />
      <h2 className="gs-heading font-display text-4xl md:text-5xl leading-tight mb-3">
        One review, <span className="italic text-ink-100">nine dimensions</span>
      </h2>
      <p className="gs-caption text-lg text-ink-100 max-w-xl leading-relaxed mb-6">
        PyABSA extracts aspect-level sentiment from raw text. No fine-tuning needed.
      </p>

      <div className="gs-review flex-1 bg-paper-100 border border-paper-300 rounded-xl p-6 md:p-8 flex flex-col justify-center">
        <p className="text-xl md:text-2xl text-ink-200 leading-relaxed mb-6">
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

        <div className="gs-f1 mt-6 flex justify-center gap-8 text-sm text-ink-50">
          <span>PyABSA: <span className="font-mono font-semibold text-signal-teal">88.3%</span> F1</span>
          <span>TF-IDF+LR: <span className="font-mono font-semibold text-ink-50">31.4%</span> F1</span>
          <span className="text-signal-teal font-medium">+56.9pp DL advantage</span>
        </div>
      </div>

      <StatLine>
        <span className="font-mono text-3xl font-semibold text-ink-300">88.3%</span>
        <span className="text-base text-ink-50">macro F1 on 203 gold triplets &middot; 5-fold CV &middot; zero-shot</span>
      </StatLine>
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

    tl.from('.gs-counts span', { autoAlpha: 0, y: 8, stagger: 0.08, duration: 0.3 }, '>-0.5')
      .from('.gs-stat', { autoAlpha: 0, y: 10, duration: 0.3 }, '>-0.1')
  })

  return (
    <div ref={containerRef} className="flex-1 flex flex-col">
      <SlideLabel num="03" label="Feature Construction" />
      <h2 className="gs-heading font-display text-4xl md:text-5xl leading-tight mb-3">
        From reviews to <span className="italic text-ink-100">time series</span>
      </h2>
      <p className="gs-caption text-lg text-ink-100 max-w-xl leading-relaxed mb-5">
        Monthly aggregation with shrinkage smoothing and MAD normalization.
      </p>

      <div className="gs-chart flex-1 bg-paper-100 border border-paper-300 rounded-xl p-4 overflow-hidden">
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

      <div className="gs-counts flex gap-6 mt-3 text-sm text-ink-50">
        <span><span className="font-mono text-lg font-semibold text-ink-300">328</span> products</span>
        <span><span className="font-mono text-lg font-semibold text-ink-300">24+</span> months</span>
        <span><span className="font-mono text-lg font-semibold text-ink-300">9</span> aspects</span>
        <span><span className="font-mono text-lg font-semibold text-ink-300">18</span> features/step</span>
      </div>

      <StatLine>
        <span className="font-mono text-3xl font-semibold text-ink-300">6&times;18</span>
        <span className="text-base text-ink-50">sliding window tensor per product &middot; shrinkage + MAD</span>
      </StatLine>
    </div>
  )
}

/* ════════════════════════════════════════════════════════════════════
   SLIDE 3 — LSTM-AE Architecture
   ════════════════════════════════════════════════════════════════════ */
function Slide3() {
  const containerRef = useSlideTimeline((tl, _el) => {
    tl.from('.gs-label', { autoAlpha: 0, x: -10, duration: 0.3 }, 0.1)
      .from('.gs-heading', { autoAlpha: 0, y: 24, duration: 0.5 }, 0.15)
      .from('.gs-caption', { autoAlpha: 0, y: 16, duration: 0.4 }, 0.3)
      .from('.gs-arch', { autoAlpha: 0, y: 16, duration: 0.4 }, 0.45)
      // Nodes appear left to right
      .from('.gs-node', { autoAlpha: 0, scale: 0.9, stagger: 0.12, duration: 0.4 }, 0.6)
      // Arrows draw in
      .from('.gs-arrow', { scaleX: 0, stagger: 0.1, duration: 0.35 }, 0.9)
      // Error highlight
      .from('.gs-error', { autoAlpha: 0, scale: 0.9, duration: 0.4 }, '>-0.1')
      .from('.gs-stat', { autoAlpha: 0, y: 10, duration: 0.3 }, '>-0.1')
  })

  const nodes = [
    { x: 0, w: 120, label: 'Input', sub: '6 × 18', color: PAP.cream },
    { x: 155, w: 130, label: 'Encoder LSTM', sub: 'hidden = 32', color: `${SIG.teal}18` },
    { x: 325, w: 80, label: 'Bottleneck', sub: 'dim = 8', color: `${SIG.teal}30` },
    { x: 445, w: 130, label: 'Decoder LSTM', sub: 'hidden = 32', color: `${SIG.teal}18` },
    { x: 610, w: 90, label: 'Reconstruction', sub: '6 × 18', color: PAP.cream },
  ]
  const arrows = [
    { x1: 122, x2: 153 }, { x1: 287, x2: 323 },
    { x1: 407, x2: 443 }, { x1: 577, x2: 608 },
  ]

  return (
    <div ref={containerRef} className="flex-1 flex flex-col">
      <SlideLabel num="04" label="LSTM-Autoencoder" />
      <h2 className="gs-heading font-display text-4xl md:text-5xl leading-tight mb-3">
        Learn normal. <span className="italic text-ink-100">Detect anomaly.</span>
      </h2>
      <p className="gs-caption text-lg text-ink-100 max-w-xl leading-relaxed mb-5">
        Trained on drift-free products only. High reconstruction error signals drift.
      </p>

      <div className="gs-arch flex-1 bg-paper-100 border border-paper-300 rounded-xl p-6 flex flex-col justify-center overflow-hidden">
        <svg viewBox="0 0 700 120" width="100%" className="overflow-visible">
          {/* Arrow connectors */}
          {arrows.map((a, i) => (
            <g key={i}>
              <line className="gs-arrow" x1={a.x1} y1={50} x2={a.x2} y2={50}
                stroke={SIG.teal} strokeWidth={2} strokeLinecap="round"
                style={{ transformOrigin: `${a.x1}px 50px` }}
              />
              <polygon className="gs-arrow" points={`${a.x2},45 ${a.x2 + 6},50 ${a.x2},55`}
                fill={SIG.teal} style={{ transformOrigin: `${a.x1}px 50px` }}
              />
            </g>
          ))}
          {/* Nodes */}
          {nodes.map((n, i) => (
            <g key={i} className="gs-node">
              <rect x={n.x} y={15} width={n.w} height={70} rx={10}
                fill={n.color} stroke={PAP.bone} strokeWidth={1.5}
              />
              <text x={n.x + n.w / 2} y={44} textAnchor="middle"
                fontSize={i === 2 ? '11' : '12'} fontWeight="500" fill={INK.black}
              >{n.label}</text>
              <text x={n.x + n.w / 2} y={62} textAnchor="middle"
                fontSize="10" fontFamily="JetBrains Mono" fill={INK.dim}
              >{n.sub}</text>
            </g>
          ))}
          {/* Compression indicator */}
          <text x={365} y={102} textAnchor="middle" fontSize="9" fill={SIG.teal} fontFamily="JetBrains Mono">
            compress
          </text>
          <path d="M290,95 L365,90 L440,95" fill="none" stroke={SIG.teal} strokeWidth={1} strokeDasharray="3 2" opacity={0.5} />
        </svg>

        {/* Error callout */}
        <div className="gs-error mt-4 mx-auto px-5 py-3 rounded-lg border-2 border-signal-red/30 bg-signal-red-light text-center">
          <p className="text-sm text-ink-200">
            <span className="font-mono font-semibold text-signal-red">Anomaly score</span> = max reconstruction error over last 3 timesteps
          </p>
          <p className="text-xs text-ink-50 mt-1">Threshold: 1.997 &middot; 3-seed ensemble &middot; 226 drift-free training products</p>
        </div>
      </div>

      <StatLine>
        <span className="font-mono text-3xl font-semibold text-ink-300">0.41</span>
        <span className="text-base text-ink-50">month avg detection delay &middot; fastest of all detectors</span>
      </StatLine>
    </div>
  )
}

/* ════════════════════════════════════════════════════════════════════
   SLIDE 4 — CUSUM Detection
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
      tl.from('.gs-cross', { autoAlpha: 0, scale: 0, duration: 0.4 }, 1.8)
        .to('.gs-cross-ring', { scale: 1.8, autoAlpha: 0, duration: 0.8, ease: 'power1.out' }, 2.0)
    }
    tl.from('.gs-stat', { autoAlpha: 0, y: 10, duration: 0.3 }, '>-0.1')
  })

  return (
    <div ref={containerRef} className="flex-1 flex flex-col">
      <SlideLabel num="05" label="CUSUM Detection" />
      <h2 className="gs-heading font-display text-4xl md:text-5xl leading-tight mb-3">
        The accumulator <span className="italic text-ink-100">that never forgets</span>
      </h2>
      <p className="gs-caption text-lg text-ink-100 max-w-xl leading-relaxed mb-5">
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

      <StatLine>
        <span className="font-mono text-3xl font-semibold text-signal-teal">62.5%</span>
        <span className="text-base text-ink-50">recall &middot; best on persistent and multi-aspect drift</span>
      </StatLine>
    </div>
  )
}

/* ════════════════════════════════════════════════════════════════════
   SLIDE 5 — Dual-Detector Ensemble
   ════════════════════════════════════════════════════════════════════ */
function Slide5() {
  const maxR = 0.7
  const barW = 80

  const containerRef = useSlideTimeline((tl, _el) => {
    tl.from('.gs-label', { autoAlpha: 0, x: -10, duration: 0.3 }, 0.1)
      .from('.gs-heading', { autoAlpha: 0, y: 24, duration: 0.5 }, 0.15)
      .from('.gs-caption', { autoAlpha: 0, y: 16, duration: 0.4 }, 0.3)
      .from('.gs-bars', { autoAlpha: 0, y: 16, duration: 0.4 }, 0.45)
      .from('.gs-bar-fill', { scaleY: 0, stagger: 0.12, duration: 0.6 }, 0.6)
      .to('.gs-faded', { opacity: 0.3, duration: 0.4 }, 1.4)
      .from('.gs-alert', { autoAlpha: 0, y: 10, stagger: 0.1, duration: 0.35 }, 1.5)
      .from('.gs-stat', { autoAlpha: 0, y: 10, duration: 0.3 }, '>-0.1')
  })

  return (
    <div ref={containerRef} className="flex-1 flex flex-col">
      <SlideLabel num="06" label="Dual-Detector Ensemble" />
      <h2 className="gs-heading font-display text-4xl md:text-5xl leading-tight mb-3">
        One detector <span className="italic text-ink-100">isn't enough</span>
      </h2>
      <p className="gs-caption text-lg text-ink-100 max-w-lg leading-relaxed mb-5">
        LSTM-AE catches transient anomalies fast. CUSUM confirms persistent degradation.
      </p>

      <div className="grid grid-cols-[1fr_220px] gap-5 flex-1 items-start">
        {/* Bar chart */}
        <div className="gs-bars bg-paper-100 border border-paper-300 rounded-xl p-5 h-full flex flex-col justify-end">
          <div className="flex items-end justify-center gap-6" style={{ height: 200 }}>
            {DETECTORS.map(d => {
              const h = (d.r / maxR) * 180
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

        {/* Alert logic */}
        <div className="space-y-3">
          <div className="gs-alert p-4 rounded-xl bg-signal-teal-light border border-signal-teal/20">
            <p className="font-mono text-xs text-signal-teal font-semibold mb-1">CUSUM — 62.5% recall</p>
            <p className="text-sm text-ink-200">Best on step (74%) &amp; multi-aspect (81%)</p>
          </div>
          <div className="gs-alert p-4 rounded-xl bg-signal-red-light border border-signal-red/20">
            <p className="font-mono text-xs text-signal-red font-semibold mb-1">LSTM-AE — 0.41m delay</p>
            <p className="text-sm text-ink-200">Best on transient (50%). Fastest detection.</p>
          </div>
          <div className="gs-alert p-4 rounded-xl bg-paper-200/60 border border-paper-300">
            <p className="text-sm text-ink-100 leading-relaxed">
              <span className="font-semibold">Alert logic:</span><br />
              LSTM-AE only &rarr; <span className="text-signal-amber font-medium">Watch</span><br />
              CUSUM fires &rarr; <span className="text-signal-red font-medium">Alert</span><br />
              Both fire &rarr; <span className="text-red-900 font-medium">Critical</span>
            </p>
          </div>
        </div>
      </div>

      <StatLine>
        <span className="text-base text-ink-50">
          <span className="font-mono font-semibold text-signal-amber">Watch</span> &rarr;{' '}
          <span className="font-mono font-semibold text-signal-red">Alert</span> &rarr;{' '}
          <span className="font-mono font-semibold text-red-900">Critical</span>
          <span className="ml-3 text-ink-50">escalation on 200 semi-synthetic cases</span>
        </span>
      </StatLine>
    </div>
  )
}

/* ════════════════════════════════════════════════════════════════════
   SLIDE 6 — Explainability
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
    <div ref={containerRef} className="flex-1 flex flex-col">
      <SlideLabel num="07" label="Explainability" />
      <h2 className="gs-heading font-display text-4xl md:text-5xl leading-tight mb-3">
        Every alert speaks <span className="italic text-ink-100">customer language</span>
      </h2>
      <p className="gs-caption text-lg text-ink-100 max-w-xl leading-relaxed mb-5">
        Aspect deltas and real review evidence ground every detection.
      </p>

      <div className="grid grid-cols-2 gap-6 flex-1 items-start">
        {/* Aspect deltas */}
        <div className="bg-paper-100 border border-paper-300 rounded-xl p-5">
          <p className="font-mono text-xs uppercase tracking-wide text-ink-50 mb-4">Aspect Delta Ranking</p>
          <div className="space-y-3">
            {DELTAS.map(({ a, d }) => (
              <div key={a} className="gs-delta-row flex items-center gap-3">
                <span className="w-3 h-3 rounded-full flex-shrink-0" style={{ backgroundColor: AC[a] || INK.med }} />
                <span className="text-sm text-ink-200 w-28 capitalize">{a}</span>
                <div className="flex-1 h-3 bg-paper-200 rounded-full overflow-hidden">
                  <div className="h-full rounded-full" style={{
                    width: `${(Math.abs(d) / maxDelta) * 100}%`,
                    backgroundColor: d < 0 ? SIG.red : SIG.teal,
                  }} />
                </div>
                <span className={`font-mono text-sm w-12 text-right ${d < 0 ? 'text-signal-red' : 'text-signal-teal'}`}>
                  {d > 0 ? '+' : ''}{d.toFixed(2)}
                </span>
              </div>
            ))}
          </div>
          <p className="text-xs text-ink-50 mt-3">Mean sentiment [t&minus;3, t] vs [t, t+3]</p>
        </div>

        {/* Review evidence */}
        <div className="space-y-3">
          <div className="gs-quote p-4 rounded-xl bg-paper-100 border border-paper-300">
            <div className="flex items-center gap-2 mb-2">
              <span className="px-2.5 py-1 rounded-full text-xs text-white font-medium" style={{ backgroundColor: AC.connectivity }}>connectivity</span>
              <span className="text-xs text-ink-50">★★★ &middot; 2016-03</span>
            </div>
            <p className="text-base text-ink-200 leading-relaxed italic">
              &ldquo;Bluetooth keeps disconnecting from my car. Have to reboot every time...&rdquo;
            </p>
          </div>
          <div className="gs-quote p-4 rounded-xl bg-paper-100 border border-paper-300">
            <div className="flex items-center gap-2 mb-2">
              <span className="px-2.5 py-1 rounded-full text-xs text-white font-medium" style={{ backgroundColor: AC.battery }}>battery</span>
              <span className="text-xs text-ink-50">★★ &middot; 2016-03</span>
            </div>
            <p className="text-base text-ink-200 leading-relaxed italic">
              &ldquo;Battery life is terrible now. Heats up constantly. Falls WAY short of expectations.&rdquo;
            </p>
          </div>
          <div className="gs-quote p-4 rounded-xl bg-paper-100 border border-paper-300">
            <div className="flex items-center gap-2 mb-2">
              <span className="px-2.5 py-1 rounded-full text-xs text-white font-medium" style={{ backgroundColor: AC.audio }}>audio</span>
              <span className="text-xs text-ink-50">★★ &middot; 2016-04</span>
            </div>
            <p className="text-base text-ink-200 leading-relaxed italic">
              &ldquo;Speaker crackles at any volume. Previous phone was much better.&rdquo;
            </p>
          </div>
        </div>
      </div>

      <StatLine>
        <span className="text-base text-ink-50">Weakly supervised &middot; human review before business action</span>
      </StatLine>
    </div>
  )
}

/* ════════════════════════════════════════════════════════════════════
   SLIDE 7 — CTA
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
      <p className="gs-label font-mono text-xs uppercase tracking-[0.2em] text-ink-50 mb-8">08 &middot; Live Demo</p>
      <h2 className="gs-heading font-display text-5xl md:text-6xl leading-tight mb-5">
        Now see it <span className="italic text-ink-100">in action</span>
      </h2>
      <p className="gs-caption text-lg text-ink-100 mb-10 max-w-md leading-relaxed">
        The IntelliSys Product Quality Workspace &mdash; monitoring 328 products across 312,100 reviews.
      </p>
      <motion.button onClick={onEnter}
        className="gs-cta px-10 py-4 rounded-xl bg-ink-300 text-paper-50 font-medium text-lg hover:bg-ink-200 transition-colors"
        whileHover={{ scale: 1.02 }} whileTap={{ scale: 0.98 }}
      >
        Enter IntelliSys Workspace
      </motion.button>
      <p className="gs-hint text-xs text-ink-50 mt-5">Press Enter or click to continue</p>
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

      <div className="relative z-10 w-full max-w-[960px] mx-8">
        <AnimatePresence mode="wait" custom={dir}>
          <motion.div
            key={slide} custom={dir} variants={slideVariants}
            initial="enter" animate="center" exit="exit"
            transition={{ duration: 0.4, ease: [0.16, 1, 0.3, 1] as const }}
            className="bg-paper-50 rounded-2xl p-8 md:p-12 shadow-2xl min-h-[520px] flex flex-col overflow-y-auto max-h-[85vh]"
          >
            {slide === 0 && <Slide0 />}
            {slide === 1 && <Slide1 />}
            {slide === 2 && <Slide2 />}
            {slide === 3 && <Slide3 />}
            {slide === 4 && <Slide4 />}
            {slide === 5 && <Slide5 />}
            {slide === 6 && <Slide6 />}
            {slide === 7 && <Slide7 onEnter={onDismiss} />}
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
