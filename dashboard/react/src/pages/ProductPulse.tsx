import { useState, useEffect, useMemo, useCallback } from 'react'
import { useSearchParams, useNavigate } from 'react-router-dom'
import { motion } from 'framer-motion'
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, ReferenceLine,
} from 'recharts'
import AlertBadge from '../components/AlertBadge'
import AspectPill, { ASPECT_COLORS } from '../components/AspectPill'

interface TimelineEntry { month: string; aspects: Record<string, number> }
interface DriftEvent {
  event_month: string; detector: string
  top_aspects: Array<{ aspect: string; delta: number; direction: string }>
}
interface ProductResult {
  parent_asin: string; product_name: string; n_events: number
  events: DriftEvent[]; timeline: TimelineEntry[]
}
interface AlertEntry {
  parent_asin: string; event_month: string; state: string
  detector: string; top_aspect: string; top_delta: number
  direction: string; lead_time: number | null
}
interface AlertsData { alerts: AlertEntry[] }
interface ExplainData { products: ProductResult[] }

const MARKER_COLORS: Record<string, string> = {
  CRITICAL: '#991B1B',
  ALERT: '#2D7D6F',
  WATCH: '#C4880D',
}

const SEVERITY_LABEL: Record<string, string> = {
  CRITICAL: 'C',
  ALERT: 'A',
  WATCH: 'W',
}

const ALL_ASPECTS = Object.keys(ASPECT_COLORS)

const ease = [0.16, 1, 0.3, 1] as const
const stagger = {
  container: { animate: { transition: { staggerChildren: 0.06 } } },
  item: { initial: { opacity: 0, y: 20 }, animate: { opacity: 1, y: 0, transition: { duration: 0.5, ease } } },
}

export default function ProductPulse() {
  const [searchParams] = useSearchParams()
  const navigate = useNavigate()
  const [explainData, setExplainData] = useState<ExplainData | null>(null)
  const [alertsData, setAlertsData] = useState<AlertsData | null>(null)
  const [selectedAsin, setSelectedAsin] = useState(searchParams.get('product') ?? '')
  const [visibleAspects, setVisibleAspects] = useState<Set<string>>(new Set())

  useEffect(() => {
    Promise.all([
      fetch('/data/explainability.json').then(r => r.json()),
      fetch('/data/alerts.json').then(r => r.json()),
    ]).then(([explain, alerts]) => {
      setExplainData(explain)
      setAlertsData(alerts)
      if (!selectedAsin && explain.products.length > 0) {
        setSelectedAsin(explain.products[0].parent_asin)
      }
    }).catch(() => {})
  }, [selectedAsin])

  const product = useMemo(
    () => explainData?.products.find(p => p.parent_asin === selectedAsin) ?? null,
    [explainData, selectedAsin],
  )

  const productAlerts = useMemo(
    () => alertsData?.alerts.filter(a => a.parent_asin === selectedAsin) ?? [],
    [alertsData, selectedAsin],
  )

  /* Aspects involved in drift events for this product */
  const driftAspects = useMemo(() => {
    const aspects = new Set<string>()
    for (const a of productAlerts) {
      if (a.top_aspect) aspects.add(a.top_aspect)
    }
    return aspects
  }, [productAlerts])

  /* Reset visible aspects to drift-relevant ones when product changes */
  useEffect(() => {
    if (driftAspects.size > 0) {
      setVisibleAspects(new Set(driftAspects))
    } else {
      // Fallback: show first 3 if no alerts
      setVisibleAspects(new Set(ALL_ASPECTS.slice(0, 3)))
    }
  }, [selectedAsin, driftAspects])

  // Build alert state lookup: month -> state
  const alertsByMonth = useMemo(() => {
    const map: Record<string, AlertEntry> = {}
    for (const a of productAlerts) {
      // Keep highest severity per month
      if (!map[a.event_month] || severityRank(a.state) < severityRank(map[a.event_month].state)) {
        map[a.event_month] = a
      }
    }
    return map
  }, [productAlerts])

  const chartData = useMemo(() => {
    if (!product) return []
    return product.timeline.map(t => ({ month: t.month.slice(0, 7), ...t.aspects }))
  }, [product])

  const toggleAspect = (asp: string) => {
    setVisibleAspects(prev => {
      const next = new Set(prev)
      if (next.has(asp)) next.delete(asp); else next.add(asp)
      return next
    })
  }

  const showAllAspects = useCallback(() => setVisibleAspects(new Set(ALL_ASPECTS)), [])
  const clearAspects = useCallback(() => setVisibleAspects(new Set()), [])
  const showDriftOnly = useCallback(() => {
    setVisibleAspects(driftAspects.size > 0 ? new Set(driftAspects) : new Set(ALL_ASPECTS.slice(0, 3)))
  }, [driftAspects])

  if (!explainData || !alertsData) return <div className="text-ink-50">Loading product data...</div>

  const aspectCount = visibleAspects.size
  const isDriftDefault = driftAspects.size > 0 && visibleAspects.size === driftAspects.size
    && [...driftAspects].every(a => visibleAspects.has(a))
  const isAllSelected = aspectCount === ALL_ASPECTS.length

  return (
    <motion.div variants={stagger.container} initial="initial" animate="animate">
      {/* Header */}
      <motion.section variants={stagger.item} className="mb-8">
        <p className="font-mono text-[10px] uppercase tracking-[0.2em] text-ink-50 mb-3">
          Product Quality Monitor
        </p>
        <h1 className="font-display text-4xl leading-tight mb-2">Product Pulse</h1>
        <p className="text-sm text-ink-100">
          Aspect sentiment over time &middot; drift events highlighted
        </p>
      </motion.section>

      {/* Product selector */}
      <motion.section variants={stagger.item} className="mb-6">
        <div className="flex flex-wrap gap-2">
          {explainData.products.map(p => (
            <button
              key={p.parent_asin}
              onClick={() => setSelectedAsin(p.parent_asin)}
              className={`px-4 py-2 rounded-full text-sm transition-all duration-300 ${
                p.parent_asin === selectedAsin
                  ? 'bg-ink-300 text-paper-50 font-medium'
                  : 'bg-paper-50 text-ink-100 border border-paper-300 hover:border-ink-50'
              }`}
            >
              {p.product_name}
            </button>
          ))}
        </div>
      </motion.section>

      {product && (
        <>
          {/* Aspect toggles with quick-select controls */}
          <motion.section variants={stagger.item} className="mb-5">
            <div className="flex items-center gap-3 mb-2">
              <div className="flex gap-1">
                <button
                  onClick={showDriftOnly}
                  className={`px-2.5 py-0.5 rounded text-[10px] font-mono uppercase tracking-wider transition-colors ${
                    isDriftDefault && !isAllSelected
                      ? 'bg-ink-200 text-paper-50'
                      : 'text-ink-50 hover:text-ink-200'
                  }`}
                >
                  Drift
                </button>
                <button
                  onClick={showAllAspects}
                  className={`px-2.5 py-0.5 rounded text-[10px] font-mono uppercase tracking-wider transition-colors ${
                    isAllSelected
                      ? 'bg-ink-200 text-paper-50'
                      : 'text-ink-50 hover:text-ink-200'
                  }`}
                >
                  All
                </button>
                <button
                  onClick={clearAspects}
                  className={`px-2.5 py-0.5 rounded text-[10px] font-mono uppercase tracking-wider transition-colors ${
                    aspectCount === 0
                      ? 'bg-ink-200 text-paper-50'
                      : 'text-ink-50 hover:text-ink-200'
                  }`}
                >
                  Clear
                </button>
              </div>
              <span className="text-[10px] text-ink-50 font-mono">
                {aspectCount} of {ALL_ASPECTS.length} aspects
              </span>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {Object.entries(ASPECT_COLORS).map(([asp, color]) => (
                <button
                  key={asp}
                  onClick={() => toggleAspect(asp)}
                  className={`px-3 py-1 rounded-full text-xs font-medium transition-all duration-200 ${
                    visibleAspects.has(asp) ? 'text-white shadow-sm' : 'text-ink-50 bg-paper-200'
                  }`}
                  style={visibleAspects.has(asp) ? { backgroundColor: color } : {}}
                >
                  {asp}
                </button>
              ))}
            </div>
          </motion.section>

          {/* Main chart */}
          <motion.section variants={stagger.item} className="mb-10">
            <div className="bg-paper-50 border border-paper-300 rounded-xl p-6">
              {/* Legend for drift markers */}
              <div className="flex items-center gap-5 mb-4 text-[11px] text-ink-100">
                <span className="text-ink-50 font-mono text-[10px] uppercase tracking-wider">Drift severity</span>
                <span className="flex items-center gap-1.5">
                  <span className="w-5 h-0" style={{ borderTop: '2.5px solid #991B1B' }} />
                  <span className="inline-flex items-center justify-center w-4 h-4 rounded-full text-[9px] font-mono font-semibold text-white" style={{ backgroundColor: '#991B1B' }}>C</span>
                  Critical
                </span>
                <span className="flex items-center gap-1.5">
                  <span className="w-5 h-0" style={{ borderTop: '2px solid #2D7D6F' }} />
                  <span className="inline-flex items-center justify-center w-4 h-4 rounded-full text-[9px] font-mono font-semibold text-white" style={{ backgroundColor: '#2D7D6F' }}>A</span>
                  Alert
                </span>
                <span className="flex items-center gap-1.5">
                  <span className="w-5 h-0 border-dashed" style={{ borderTop: '2px dashed #C4880D' }} />
                  <span className="inline-flex items-center justify-center w-4 h-4 rounded-full text-[9px] font-mono font-semibold text-white" style={{ backgroundColor: '#C4880D' }}>W</span>
                  Watch
                </span>
              </div>

              <ResponsiveContainer width="100%" height={400}>
                <LineChart data={chartData} margin={{ top: 36, right: 16, left: 0, bottom: 8 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E8E5DF" />
                  <XAxis dataKey="month" tick={{ fontSize: 9, fill: '#6B6B63', fontFamily: 'JetBrains Mono' }} interval="preserveStartEnd" />
                  <YAxis domain={[-1.2, 1.2]} tick={{ fontSize: 10, fill: '#6B6B63', fontFamily: 'JetBrains Mono' }} axisLine={false} />
                  <Tooltip
                    content={({ active, payload, label }) => {
                      if (!active || !payload) return null
                      const visible = payload.filter(p => visibleAspects.has(p.dataKey as string))
                      if (visible.length === 0) return null
                      return (
                        <div style={{ backgroundColor: '#FDFCFA', border: '1px solid #E8E5DF', borderRadius: 8, padding: '8px 12px', fontSize: 11 }}>
                          <p style={{ fontFamily: 'JetBrains Mono', fontSize: 10, color: '#6B6B63', marginBottom: 4 }}>{label}</p>
                          {visible
                            .sort((a, b) => Math.abs(b.value as number) - Math.abs(a.value as number))
                            .map(entry => (
                              <div key={entry.dataKey as string} style={{ display: 'flex', alignItems: 'center', gap: 6, padding: '1px 0' }}>
                                <span style={{ width: 8, height: 8, borderRadius: '50%', backgroundColor: entry.color, flexShrink: 0 }} />
                                <span style={{ color: '#3D3D37' }}>{entry.dataKey}</span>
                                <span style={{ fontFamily: 'JetBrains Mono', color: '#1B1B18', marginLeft: 'auto', fontWeight: 500 }}>
                                  {(entry.value as number).toFixed(3)}
                                </span>
                              </div>
                            ))}
                        </div>
                      )
                    }}
                  />
                  <ReferenceLine y={0} stroke="#D4D0C8" />

                  {Object.entries(ASPECT_COLORS).map(([asp, color], i) => (
                    <Line
                      key={asp} type="monotone" dataKey={asp}
                      stroke={visibleAspects.has(asp) ? color : 'transparent'}
                      strokeWidth={visibleAspects.has(asp) ? 2 : 0}
                      dot={false} connectNulls
                      animationDuration={1200}
                      animationBegin={i * 100}
                      animationEasing="ease-out"
                    />
                  ))}

                  {/* Drift markers — compact severity labels */}
                  {Object.entries(alertsByMonth).map(([month, alert]) => (
                    <ReferenceLine
                      key={month}
                      x={month}
                      stroke={MARKER_COLORS[alert.state] ?? '#9C9C94'}
                      strokeDasharray={alert.state === 'WATCH' ? '6 3' : undefined}
                      strokeWidth={alert.state === 'CRITICAL' ? 2.5 : 1.5}
                      label={{
                        value: SEVERITY_LABEL[alert.state] ?? alert.state,
                        position: 'top',
                        fontSize: 11,
                        fontWeight: 700,
                        fontFamily: 'JetBrains Mono',
                        fill: MARKER_COLORS[alert.state] ?? '#9C9C94',
                      }}
                    />
                  ))}
                </LineChart>
              </ResponsiveContainer>
            </div>
          </motion.section>

          {/* Event timeline */}
          <motion.section variants={stagger.item}>
            <hr className="rule mb-6" />
            <p className="font-mono text-[10px] uppercase tracking-[0.2em] text-ink-50 mb-5">
              Alert Timeline &middot; {productAlerts.length} events
            </p>
            <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-3">
              {productAlerts.map((alert, i) => (
                <motion.div
                  key={i}
                  variants={stagger.item}
                  onClick={() => navigate(`/root-cause?product=${alert.parent_asin}&month=${alert.event_month}`)}
                  className="p-4 rounded-xl bg-paper-50 border border-paper-300 hover:shadow-sm hover:border-paper-400 transition-all cursor-pointer"
                >
                  <div className="flex items-center justify-between mb-2">
                    <span className="font-mono text-sm font-medium text-ink-300">{alert.event_month}</span>
                    <AlertBadge state={alert.state} />
                  </div>
                  <div className="flex items-center gap-2 mb-1.5">
                    {alert.top_aspect && <AspectPill aspect={alert.top_aspect} />}
                    <span className={`font-mono text-xs ${alert.direction === 'deterioration' ? 'text-signal-red' : 'text-signal-teal'}`}>
                      {alert.top_delta > 0 ? '+' : ''}{alert.top_delta.toFixed(2)}
                    </span>
                  </div>
                  {alert.lead_time && (
                    <p className="text-[10px] text-signal-amber font-mono">
                      LSTM-AE warned {alert.lead_time}m before CUSUM confirmed
                    </p>
                  )}
                </motion.div>
              ))}
            </div>
          </motion.section>
        </>
      )}
    </motion.div>
  )
}

function severityRank(state: string): number {
  if (state === 'CRITICAL') return 0
  if (state === 'ALERT') return 1
  if (state === 'WATCH') return 2
  return 3
}
