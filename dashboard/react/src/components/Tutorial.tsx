import { useState, useEffect, useCallback } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, Cell, LineChart, Line, ReferenceLine,
} from 'recharts'
import { useCountUp } from '../hooks/useCountUp'

interface Props { onDismiss: () => void }

const TOTAL_SLIDES = 8

// --- Mock data ---
const ASPECT_PROFILES_A = [
  { aspect: 'battery', score: 0.82 }, { aspect: 'camera', score: 0.75 },
  { aspect: 'display', score: 0.88 }, { aspect: 'software', score: -0.45 },
  { aspect: 'build', score: 0.71 }, { aspect: 'performance', score: -0.32 },
]
const ASPECT_PROFILES_B = [
  { aspect: 'battery', score: -0.61 }, { aspect: 'camera', score: 0.22 },
  { aspect: 'display', score: 0.35 }, { aspect: 'software', score: 0.79 },
  { aspect: 'build', score: -0.48 }, { aspect: 'performance', score: 0.85 },
]
const ABSA_COMPARISON = [
  { name: 'PyABSA', f1: 0.883 },
  { name: 'TF-IDF+LR', f1: 0.314 },
]
const TIMELINE_MOCK = Array.from({ length: 24 }, (_, i) => {
  const base = 0.6 - (i > 14 ? (i - 14) * 0.06 : 0)
  return {
    month: `${2015 + Math.floor(i / 12)}-${String((i % 12) + 1).padStart(2, '0')}`,
    raw: base + (Math.sin(i * 0.7) * 0.15) + (Math.random() - 0.5) * 0.2,
    smoothed: base + (Math.sin(i * 0.7) * 0.05),
  }
})
const DETECTOR_COMPARISON = [
  { method: 'CUSUM', recall: 0.625, delay: 0.95 },
  { method: 'LSTM-AE', recall: 0.46, delay: 0.41 },
  { method: 'PELT', recall: 0.225, delay: 0.49 },
  { method: 'Star Rating', recall: 0.025, delay: 0.6 },
]
const ASPECT_DELTAS = [
  { aspect: 'connectivity', delta: -0.90 },
  { aspect: 'battery', delta: -0.57 },
  { aspect: 'audio', delta: -0.48 },
  { aspect: 'performance', delta: -0.37 },
  { aspect: 'display', delta: -0.26 },
]

const slideVariants = {
  enter: (d: number) => ({ x: d > 0 ? 200 : -200, opacity: 0 }),
  center: { x: 0, opacity: 1 },
  exit: (d: number) => ({ x: d < 0 ? 200 : -200, opacity: 0 }),
}

function CountVal({ target, suffix = '' }: { target: number; suffix?: string }) {
  const v = useCountUp(target, 1200)
  return <>{v.toLocaleString()}{suffix}</>
}

/** Inline equation renderer — renders math-like notation with styled spans */
function Eq({ children }: { children: React.ReactNode }) {
  return <span className="font-mono text-xs text-ink-200 bg-paper-200/60 px-2 py-0.5 rounded inline-block">{children}</span>
}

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
            className="bg-paper-50 rounded-2xl p-10 md:p-12 shadow-2xl min-h-[500px] flex flex-col overflow-y-auto max-h-[85vh]"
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

// --- Shared slide label ---
function SlideLabel({ num, label }: { num: string; label: string }) {
  return (
    <div className="flex items-center gap-3 mb-5">
      <span className="font-mono text-[10px] text-signal-red font-semibold">{num}</span>
      <span className="font-mono text-[10px] uppercase tracking-[0.2em] text-ink-50">{label}</span>
    </div>
  )
}

// ======== SLIDE 0: The Problem ========
function Slide0() {
  return (
    <div className="flex-1 flex flex-col">
      <SlideLabel num="01" label="The Problem" />
      <h2 className="font-display text-3xl leading-tight mb-3">
        Star ratings hide <span className="italic text-ink-100">what actually matters</span>
      </h2>
      <p className="text-sm text-ink-100 mb-2 max-w-lg leading-relaxed italic">
        Can multivariate aspect-sentiment sequences reveal drift earlier than aggregate star ratings?
      </p>
      <p className="text-sm text-ink-100 mb-6 max-w-lg leading-relaxed">
        Star ratings caught only <span className="font-mono font-semibold text-signal-red">2.5%</span> of
        drift events in our 200-case benchmark. Aspect-level analysis is essential.
      </p>
      <div className="grid grid-cols-2 gap-5 flex-1">
        {[
          { label: 'Phone A', rating: '3.8', data: ASPECT_PROFILES_A, verdict: 'Great hardware, broken software' },
          { label: 'Phone B', rating: '3.8', data: ASPECT_PROFILES_B, verdict: 'Great software, degraded hardware' },
        ].map(phone => (
          <div key={phone.label} className="p-4 rounded-xl bg-paper-100 border border-paper-300">
            <div className="flex items-baseline justify-between mb-2">
              <span className="text-sm font-medium text-ink-200">{phone.label}</span>
              <span className="font-mono text-lg text-ink-300">{phone.rating} ★</span>
            </div>
            <ResponsiveContainer width="100%" height={130}>
              <BarChart data={phone.data} layout="vertical" margin={{ left: 4, right: 8 }}>
                <XAxis type="number" domain={[-1, 1]} hide />
                <YAxis type="category" dataKey="aspect" tick={{ fontSize: 9, fill: '#6B6B63' }} width={75} axisLine={false} tickLine={false} />
                <Bar dataKey="score" radius={[0, 3, 3, 0]} barSize={9}>
                  {phone.data.map((d, i) => <Cell key={i} fill={d.score > 0 ? '#2D7D6F' : '#D4483B'} />)}
                </Bar>
                <ReferenceLine x={0} stroke="#D4D0C8" />
              </BarChart>
            </ResponsiveContainer>
            <p className="text-[10px] text-ink-50 mt-1 text-center">{phone.verdict}</p>
          </div>
        ))}
      </div>
    </div>
  )
}

// ======== SLIDE 1: Aspect Extraction ========
function Slide1() {
  return (
    <div className="flex-1 flex flex-col">
      <SlideLabel num="02" label="Aspect-Based Sentiment Analysis" />
      <h2 className="font-display text-3xl leading-tight mb-3">
        Extracting <span className="italic text-ink-100">what users feel</span> per dimension
      </h2>
      <p className="text-sm text-ink-100 mb-5 max-w-xl leading-relaxed">
        PyABSA (FAST-LSA-T-V2 APC) — a BERT-based (~110M params) aspect polarity classifier.
        Zero-shot on our domain: no fine-tuning. 9 canonical aspects with synonym dictionary collapse.
      </p>

      <div className="grid grid-cols-[1fr_260px] gap-6 flex-1 items-start">
        <div className="space-y-4">
          {/* Annotated review */}
          <div className="p-4 rounded-xl bg-paper-100 border border-paper-300">
            <p className="text-[10px] font-mono text-ink-50 uppercase tracking-wide mb-2">Example Extraction</p>
            <p className="text-sm text-ink-200 leading-relaxed">
              &ldquo;The <span className="px-1 py-0.5 rounded bg-[#C47D5C]/15 text-[#C47D5C] font-medium">battery</span> dies
              after 2 hours, but the <span className="px-1 py-0.5 rounded bg-[#B5728A]/15 text-[#B5728A] font-medium">camera</span> is
              still excellent. <span className="px-1 py-0.5 rounded bg-[#5B86AB]/15 text-[#5B86AB] font-medium">Software</span> update
              made everything slower.&rdquo;
            </p>
            <div className="mt-3 flex flex-wrap gap-2">
              {[{ a: 'battery', s: -0.92, c: '#C47D5C' }, { a: 'camera', s: 0.85, c: '#B5728A' }, { a: 'software', s: -0.78, c: '#5B86AB' }].map(t => (
                <div key={t.a} className="flex items-center gap-1.5 text-xs px-2 py-1 rounded-full border border-paper-300">
                  <span className="w-2 h-2 rounded-full" style={{ backgroundColor: t.c }} />
                  <span className="capitalize text-ink-200">{t.a}</span>
                  <span className={`font-mono font-medium ${t.s > 0 ? 'text-signal-teal' : 'text-signal-red'}`}>{t.s > 0 ? '+' : ''}{t.s.toFixed(2)}</span>
                </div>
              ))}
            </div>
          </div>
          {/* Pipeline mini-diagram */}
          <div className="flex items-center gap-2 text-[10px] font-mono text-ink-50">
            <span className="px-2 py-1 bg-paper-200 rounded">Review text</span>
            <span>&rarr;</span>
            <span className="px-2 py-1 bg-signal-teal-light text-signal-teal rounded">BERT encoder</span>
            <span>&rarr;</span>
            <span className="px-2 py-1 bg-signal-teal-light text-signal-teal rounded">APC head</span>
            <span>&rarr;</span>
            <span className="px-2 py-1 bg-paper-200 rounded">9 aspect scores</span>
          </div>
          {/* Sentiment formula */}
          <div className="p-3 rounded-lg bg-paper-200/40 border border-paper-300">
            <p className="text-[10px] text-ink-50 mb-1">Polarity score per review-aspect pair:</p>
            <Eq>s(r, a) = P(positive) - P(negative)</Eq>
          </div>
        </div>

        {/* F1 comparison */}
        <div className="p-4 rounded-xl bg-paper-100 border border-paper-300">
          <p className="text-[10px] font-mono text-ink-50 uppercase tracking-wide mb-3">Macro F1 (5-fold CV, 203 triplets)</p>
          <div className="space-y-4">
            {ABSA_COMPARISON.map(m => (
              <div key={m.name}>
                <div className="flex items-baseline justify-between mb-1">
                  <span className="text-sm text-ink-200">{m.name}</span>
                  <span className="stat-value text-xl text-ink-300">{(m.f1 * 100).toFixed(1)}%</span>
                </div>
                <div className="h-2 rounded-full bg-paper-200 overflow-hidden">
                  <motion.div className="h-full rounded-full" style={{ backgroundColor: m.name === 'PyABSA' ? '#2D7D6F' : '#D4D0C8' }}
                    initial={{ width: 0 }} animate={{ width: `${m.f1 * 100}%` }}
                    transition={{ duration: 1, delay: 0.3, ease: [0.16, 1, 0.3, 1] as const }}
                  />
                </div>
              </div>
            ))}
          </div>
          <div className="mt-3 p-2 rounded-lg bg-signal-teal-light text-signal-teal text-xs font-medium text-center">
            +56.9pp DL advantage (p &lt; 0.001)
          </div>
        </div>
      </div>
    </div>
  )
}

// ======== SLIDE 2: Temporal Signals ========
function Slide2() {
  return (
    <div className="flex-1 flex flex-col">
      <SlideLabel num="03" label="Feature Construction" />
      <h2 className="font-display text-3xl leading-tight mb-3">
        From reviews to <span className="italic text-ink-100">input tensors</span>
      </h2>
      <p className="text-sm text-ink-100 mb-4 max-w-xl leading-relaxed">
        Monthly aggregation with shrinkage smoothing and MAD normalization.
        Each product becomes a multivariate time series consumed by all detectors.
      </p>

      <div className="flex items-baseline gap-6 mb-4">
        {[{ v: 328, l: 'Products' }, { v: 24, l: 'Min. months', s: '+' }, { v: 9, l: 'Aspects' }, { v: 18, l: 'Features/step', s: '' }].map(s => (
          <div key={s.l}>
            <span className="stat-value text-2xl text-ink-300"><CountVal target={s.v} suffix={s.s} /></span>
            <span className="text-[10px] text-ink-50 ml-1.5">{s.l}</span>
          </div>
        ))}
      </div>

      {/* Feature tensor explanation */}
      <div className="grid grid-cols-2 gap-4 mb-4">
        <div className="p-4 rounded-xl bg-paper-100 border border-paper-300">
          <p className="text-[10px] font-mono text-ink-50 uppercase tracking-wide mb-2">Sliding Window</p>
          <Eq>X&#8346; = [x&#8346;&#8331;&#8325;, ..., x&#8346;] &isin; &reals;&#8310;&times;&#185;&#8312;</Eq>
          <p className="text-[10px] text-ink-100 mt-2 leading-relaxed">
            6-month sliding window. Each timestep: 9 normalized aspect scores + 9 binary missingness masks.
          </p>
        </div>
        <div className="p-4 rounded-xl bg-paper-100 border border-paper-300">
          <p className="text-[10px] font-mono text-ink-50 uppercase tracking-wide mb-2">Shrinkage Smoothing</p>
          <p className="text-[10px] text-ink-100 leading-relaxed">
            n=0 masked, n=1-2 shrunk toward global mean (k=5),
            n&ge;3 raw. MAD-normalized per product per aspect (floor=0.1).
          </p>
        </div>
      </div>

      {/* Chart */}
      <div className="flex-1 bg-paper-100 border border-paper-300 rounded-xl p-4">
        <div className="flex gap-4 mb-2 text-[10px] text-ink-50">
          <span className="flex items-center gap-1.5"><span className="w-5 h-px bg-ink-50 inline-block opacity-40" /> Raw</span>
          <span className="flex items-center gap-1.5"><span className="w-5 h-0.5 bg-signal-teal inline-block rounded" /> Smoothed</span>
        </div>
        <ResponsiveContainer width="100%" height={160}>
          <LineChart data={TIMELINE_MOCK} margin={{ top: 4, right: 8, left: 0, bottom: 4 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#E8E5DF" />
            <XAxis dataKey="month" tick={{ fontSize: 8, fill: '#9C9C94', fontFamily: 'JetBrains Mono' }} interval={3} />
            <YAxis tick={{ fontSize: 8, fill: '#9C9C94' }} domain={[-0.2, 1]} axisLine={false} />
            <Line type="monotone" dataKey="raw" stroke="#D4D0C8" strokeWidth={1} dot={{ r: 1.5, fill: '#D4D0C8' }} />
            <Line type="monotone" dataKey="smoothed" stroke="#2D7D6F" strokeWidth={2.5} dot={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  )
}

// ======== SLIDE 3: LSTM-AE Architecture (NEW) ========
function Slide3() {
  return (
    <div className="flex-1 flex flex-col">
      <SlideLabel num="04" label="LSTM-Autoencoder Architecture" />
      <h2 className="font-display text-3xl leading-tight mb-3">
        Deep temporal <span className="italic text-ink-100">reconstruction</span>
      </h2>
      <p className="text-sm text-ink-100 mb-4 max-w-xl leading-relaxed">
        Trained on drift-free products only. At inference, high reconstruction error signals anomalous
        temporal patterns the model hasn't seen — potential drift events.
      </p>

      {/* Generated diagram */}
      <div className="rounded-xl overflow-hidden border border-paper-300 mb-4" style={{ mixBlendMode: 'multiply' }}>
        <img
          src="/images/lstm-ae-architecture.jpg"
          alt="LSTM-AE Architecture: Input → Encoder LSTM (h=32) → 8-dim Bottleneck → Decoder LSTM → Reconstruction → Loss"
          className="w-full"
          style={{ mixBlendMode: 'multiply', maxHeight: '240px', objectFit: 'contain' }}
        />
      </div>

      {/* Equations + training details */}
      <div className="grid grid-cols-2 gap-4">
        <div className="p-3 rounded-xl bg-paper-100 border border-paper-300">
          <p className="text-[10px] font-mono text-ink-50 uppercase tracking-wide mb-2">Masked MSE Loss</p>
          <Eq>&Lscr; = &sum;(1 - m) &middot; (s - s&#770;)&sup2; / &sum;(1 - m)</Eq>
          <p className="text-[10px] text-ink-100 mt-1.5">Only backprop through non-masked timesteps</p>
        </div>
        <div className="p-3 rounded-xl bg-paper-100 border border-paper-300">
          <p className="text-[10px] font-mono text-ink-50 uppercase tracking-wide mb-2">Anomaly Score</p>
          <Eq>A&#8346; = max(e&#8346;&#8331;&#8322;, e&#8346;&#8331;&#8321;, e&#8346;)</Eq>
          <p className="text-[10px] text-ink-100 mt-1.5">Max recon error over last 3 timesteps. Threshold: 1.997</p>
        </div>
      </div>

      {/* Training metadata */}
      <div className="flex gap-4 mt-3 text-[10px] font-mono text-ink-50">
        <span>hidden=32</span><span>&middot;</span>
        <span>latent=8</span><span>&middot;</span>
        <span>3-seed ensemble</span><span>&middot;</span>
        <span>226 drift-free products</span><span>&middot;</span>
        <span>70/15/15 split</span>
      </div>
    </div>
  )
}

// ======== SLIDE 4: CUSUM Detection (NEW) ========
function Slide4() {
  return (
    <div className="flex-1 flex flex-col">
      <SlideLabel num="05" label="Statistical Drift Detection" />
      <h2 className="font-display text-3xl leading-tight mb-3">
        CUSUM: <span className="italic text-ink-100">persistent degradation monitor</span>
      </h2>
      <p className="text-sm text-ink-100 mb-4 max-w-xl leading-relaxed">
        Two-sided Cumulative Sum control chart applied per-aspect. Detects sustained shifts
        in the mean sentiment level — ideal for gradual quality degradation.
      </p>

      {/* Generated diagram */}
      <div className="rounded-xl overflow-hidden border border-paper-300 mb-4" style={{ mixBlendMode: 'multiply' }}>
        <img
          src="/images/cusum-control-chart.jpg"
          alt="Two-sided CUSUM control chart showing cumulative sum accumulation, threshold crossing, and cooldown period"
          className="w-full"
          style={{ mixBlendMode: 'multiply', maxHeight: '240px', objectFit: 'contain' }}
        />
      </div>

      {/* Equations */}
      <div className="grid grid-cols-3 gap-3">
        <div className="p-3 rounded-xl bg-paper-100 border border-paper-300">
          <p className="text-[10px] font-mono text-ink-50 uppercase tracking-wide mb-2">Upper CUSUM</p>
          <Eq>C&#8346;&#8314; = max(0, C&#8346;&#8331;&#8321;&#8314; + x&#8346; - &mu; - k)</Eq>
        </div>
        <div className="p-3 rounded-xl bg-paper-100 border border-paper-300">
          <p className="text-[10px] font-mono text-ink-50 uppercase tracking-wide mb-2">Lower CUSUM</p>
          <Eq>C&#8346;&#8315; = max(0, C&#8346;&#8331;&#8321;&#8315; + &mu; - x&#8346; - k)</Eq>
        </div>
        <div className="p-3 rounded-xl bg-paper-100 border border-paper-300">
          <p className="text-[10px] font-mono text-ink-50 uppercase tracking-wide mb-2">Parameters</p>
          <p className="text-[10px] text-ink-200 font-mono leading-relaxed">
            k = 0.5 (drift)<br />h = 4 (threshold)<br />cooldown = 2 months
          </p>
        </div>
      </div>
    </div>
  )
}

// ======== SLIDE 5: Ensemble Results ========
function Slide5() {
  return (
    <div className="flex-1 flex flex-col">
      <SlideLabel num="06" label="Dual-Detector Ensemble" />
      <h2 className="font-display text-3xl leading-tight mb-3">
        One detector <span className="italic text-ink-100">isn't enough</span>
      </h2>
      <p className="text-sm text-ink-100 mb-5 max-w-lg leading-relaxed">
        LSTM-AE catches transient anomalies fast. CUSUM confirms persistent degradation.
        Together: comprehensive early warning on 200 semi-synthetic benchmark cases.
      </p>

      <div className="grid grid-cols-[1fr_240px] gap-5 flex-1 items-start">
        <div className="bg-paper-100 border border-paper-300 rounded-xl p-4">
          <ResponsiveContainer width="100%" height={200}>
            <BarChart data={DETECTOR_COMPARISON} margin={{ left: 4, right: 16, top: 8, bottom: 4 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#E8E5DF" vertical={false} />
              <XAxis dataKey="method" tick={{ fontSize: 10, fill: '#3D3D37' }} axisLine={false} tickLine={false} />
              <YAxis domain={[0, 0.8]} tickFormatter={(v: number) => `${(v * 100).toFixed(0)}%`} tick={{ fontSize: 9, fill: '#9C9C94', fontFamily: 'JetBrains Mono' }} axisLine={false} />
              <Tooltip formatter={(v: number) => `${(v * 100).toFixed(1)}%`} contentStyle={{ backgroundColor: '#FDFCFA', border: '1px solid #E8E5DF', borderRadius: 8, fontSize: 11 }} />
              <Bar dataKey="recall" radius={[4, 4, 0, 0]} barSize={36}>
                {DETECTOR_COMPARISON.map((d, i) => (
                  <Cell key={i} fill={d.method === 'CUSUM' ? '#2D7D6F' : d.method === 'LSTM-AE' ? '#D4483B' : '#D4D0C8'} opacity={d.method === 'PELT' || d.method === 'Star Rating' ? 0.3 : 1} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
          <p className="text-[10px] text-ink-50 text-center mt-1">
            PELT (22.5%) and Star Rating (2.5%) evaluated and <span className="line-through">retired</span>
          </p>
        </div>

        <div className="space-y-3">
          <div className="p-3 rounded-xl bg-signal-teal-light border border-signal-teal/20">
            <p className="font-mono text-[10px] text-signal-teal font-semibold">CUSUM — 62.5% recall</p>
            <p className="text-[10px] text-ink-200 mt-1">Best on step (74%) and multi-aspect (81%) drift</p>
          </div>
          <div className="p-3 rounded-xl bg-signal-red-light border border-signal-red/20">
            <p className="font-mono text-[10px] text-signal-red font-semibold">LSTM-AE — 0.41m delay</p>
            <p className="text-[10px] text-ink-200 mt-1">Best on transient (50%). Fastest detection.</p>
          </div>
          <div className="p-3 rounded-xl bg-paper-200/60 border border-paper-300">
            <p className="text-[10px] text-ink-100 leading-relaxed">
              <span className="font-semibold">Alert logic:</span><br />
              LSTM-AE only → <span className="text-signal-amber font-medium">Watch</span><br />
              CUSUM fires → <span className="text-signal-red font-medium">Alert</span><br />
              Both fire → <span className="text-red-900 font-medium">Critical</span>
            </p>
          </div>
        </div>
      </div>
    </div>
  )
}

// ======== SLIDE 6: Explainability ========
function Slide6() {
  return (
    <div className="flex-1 flex flex-col">
      <SlideLabel num="07" label="Explainability & Attribution" />
      <h2 className="font-display text-3xl leading-tight mb-3">
        What drove <span className="italic text-ink-100">each drift event?</span>
      </h2>
      <p className="text-sm text-ink-100 mb-4 max-w-xl leading-relaxed">
        Two complementary attribution methods ground every alert in evidence:
      </p>

      <div className="grid grid-cols-2 gap-5 flex-1 items-start">
        <div className="space-y-3">
          {/* Aspect deltas */}
          <div className="bg-paper-100 border border-paper-300 rounded-xl p-4">
            <p className="text-[10px] font-mono text-ink-50 uppercase tracking-wide mb-2">Aspect Delta Ranking</p>
            <ResponsiveContainer width="100%" height={150}>
              <BarChart data={ASPECT_DELTAS} layout="vertical" margin={{ left: 4, right: 12 }}>
                <XAxis type="number" tick={{ fontSize: 8, fill: '#9C9C94', fontFamily: 'JetBrains Mono' }} />
                <YAxis type="category" dataKey="aspect" tick={{ fontSize: 9, fill: '#3D3D37' }} width={75} axisLine={false} tickLine={false} />
                <Bar dataKey="delta" radius={[0, 3, 3, 0]} barSize={10}>
                  {ASPECT_DELTAS.map((d, i) => <Cell key={i} fill={d.delta < 0 ? '#D4483B' : '#2D7D6F'} />)}
                </Bar>
                <ReferenceLine x={0} stroke="#9C9C94" strokeDasharray="3 3" />
              </BarChart>
            </ResponsiveContainer>
            <p className="text-[10px] text-ink-100 mt-1">Mean sentiment [t-3, t] vs [t, t+3]</p>
          </div>
          {/* Recon error formula */}
          <div className="p-3 rounded-lg bg-paper-200/40 border border-paper-300">
            <p className="text-[10px] text-ink-50 mb-1">Per-aspect reconstruction contribution:</p>
            <Eq>c(a, t) = |s(a,t) - s&#770;(a,t)| / &sum; |s - s&#770;|</Eq>
          </div>
        </div>

        {/* Review evidence */}
        <div className="space-y-3">
          <div className="p-3 rounded-xl bg-paper-100 border border-paper-300">
            <div className="flex items-center gap-2 mb-1.5">
              <span className="px-2 py-0.5 rounded-full text-[9px] text-white font-medium bg-[#C4A94D]">connectivity</span>
              <span className="text-[10px] text-ink-50">★★★ &middot; 2016-03</span>
            </div>
            <p className="text-[10px] text-ink-200 leading-relaxed italic">
              &ldquo;Bluetooth keeps disconnecting from my car. Have to reboot every time...&rdquo;
            </p>
          </div>
          <div className="p-3 rounded-xl bg-paper-100 border border-paper-300">
            <div className="flex items-center gap-2 mb-1.5">
              <span className="px-2 py-0.5 rounded-full text-[9px] text-white font-medium bg-[#C47D5C]">battery</span>
              <span className="text-[10px] text-ink-50">★★ &middot; 2016-03</span>
            </div>
            <p className="text-[10px] text-ink-200 leading-relaxed italic">
              &ldquo;Battery life is terrible now. Heats up constantly. Falls WAY short.&rdquo;
            </p>
          </div>
          <p className="text-[10px] text-ink-50 leading-relaxed p-2">
            Every alert is grounded in real customer language — not just statistical scores.
            Weakly supervised: human review required before action.
          </p>
        </div>
      </div>
    </div>
  )
}

// ======== SLIDE 7: CTA ========
function Slide7({ onEnter }: { onEnter: () => void }) {
  return (
    <div className="flex-1 flex flex-col items-center justify-center text-center py-8">
      <p className="font-mono text-[10px] uppercase tracking-[0.2em] text-ink-50 mb-6">08 &middot; Live Demo</p>
      <h2 className="font-display text-5xl leading-tight mb-4">
        Now see it <span className="italic text-ink-100">in action</span>
      </h2>
      <p className="text-ink-100 mb-10 max-w-md leading-relaxed">
        The IntelliSys Product Quality Workspace — monitoring 328 products
        with dual-detector early warning across 312,100 reviews.
      </p>
      <motion.button onClick={onEnter}
        className="px-8 py-4 rounded-xl bg-ink-300 text-paper-50 font-medium text-base hover:bg-ink-200 transition-colors"
        whileHover={{ scale: 1.02 }} whileTap={{ scale: 0.98 }}
      >
        Enter IntelliSys Workspace
      </motion.button>
      <p className="text-[10px] text-ink-50 mt-4">Press Enter or click to continue</p>
    </div>
  )
}
