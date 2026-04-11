// Page 5 — Explainability: aspect attribution for detected drift events
// Consumes dashboard/data/explainability.json exported by notebook 04
import { useState, useEffect, useMemo } from 'react'
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer,
  LineChart, Line, Legend, ReferenceLine, Cell,
} from 'recharts'

interface AspectEntry {
  aspect: string
  delta: number
  direction: string
  confidence: string
  recon_contrib?: number
}

interface Quote {
  text: string
  aspect: string
  sentiment: number
  stars: number
  month: string
}

interface DriftEvent {
  event_month: string
  detector: string
  top_aspects: AspectEntry[]
  agreement: string
  quotes: Quote[]
}

interface ActionItem {
  aspect: string
  severity: number
  direction: string
  evidence_strength: string
}

interface TimelineEntry {
  month: string
  aspects: Record<string, number>
}

interface ProductResult {
  parent_asin: string
  product_name: string
  n_events: number
  events: DriftEvent[]
  timeline: TimelineEntry[]
  action_items: ActionItem[]
}

interface ExplainabilityData {
  products: ProductResult[]
  summary: {
    n_products: number
  }
}

const ASPECT_COLORS: Record<string, string> = {
  audio: '#66c2a5', battery: '#fc8d62', build: '#8da0cb',
  camera: '#e78ac3', charging: '#a6d854', connectivity: '#ffd92f',
  display: '#e5c494', performance: '#b3b3b3', software: '#1f78b4',
}

export default function Explainability() {
  const [data, setData] = useState<ExplainabilityData | null>(null)
  const [selectedProduct, setSelectedProduct] = useState<string>('')
  const [selectedEvent, setSelectedEvent] = useState<number>(0)
  const [error, setError] = useState<string>('')

  useEffect(() => {
    fetch('/data/explainability.json')
      .then(res => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`)
        return res.json()
      })
      .then(d => {
        setData(d)
        if (d.products.length > 0) setSelectedProduct(d.products[0].parent_asin)
      })
      .catch(e => setError(`Failed to load explainability data: ${e instanceof Error ? e.message : String(e)}`))
  }, [])

  const product = useMemo(
    () => data?.products.find(p => p.parent_asin === selectedProduct) ?? null,
    [data, selectedProduct],
  )

  const event = useMemo(
    () => product?.events[selectedEvent] ?? null,
    [product, selectedEvent],
  )

  // Transform timeline for recharts
  const timelineData = useMemo(() => {
    if (!product) return []
    return product.timeline.map(t => ({
      month: t.month,
      ...t.aspects,
    }))
  }, [product])

  if (error) return <div className="text-red-400 p-8">{error}</div>
  if (!data) return <div className="text-gray-400 p-8">Loading explainability data...</div>

  return (
    <div className="space-y-8">
      <h1 className="text-2xl font-semibold">Explainability & Attribution</h1>

      {/* Product selector */}
      <div className="flex items-center gap-4">
        <label className="text-sm text-gray-400">Product:</label>
        <select
          value={selectedProduct}
          onChange={e => { setSelectedProduct(e.target.value); setSelectedEvent(0) }}
          className="bg-gray-800 border border-gray-700 rounded-lg px-3 py-2 text-sm"
        >
          {data.products.map(p => (
            <option key={p.parent_asin} value={p.parent_asin}>
              {p.product_name.slice(0, 50)} ({p.n_events} events)
            </option>
          ))}
        </select>
      </div>

      {product && (
        <>
          {/* Aspect sentiment timeline */}
          <div className="bg-gray-900 border border-gray-800 rounded-xl p-6">
            <h2 className="text-sm font-medium text-gray-400 mb-4 uppercase tracking-wide">
              Aspect Sentiment Timeline
            </h2>
            <ResponsiveContainer width="100%" height={300}>
              <LineChart data={timelineData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                <XAxis dataKey="month" tick={{ fontSize: 10, fill: '#6b7280' }} interval="preserveStartEnd" />
                <YAxis tick={{ fontSize: 11, fill: '#6b7280' }} domain={[-1, 1]} />
                <Tooltip contentStyle={{ backgroundColor: '#111827', border: '1px solid #374151' }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                {Object.keys(ASPECT_COLORS).map(asp => (
                  <Line
                    key={asp}
                    type="monotone"
                    dataKey={asp}
                    stroke={ASPECT_COLORS[asp]}
                    strokeWidth={1.5}
                    dot={false}
                    connectNulls
                  />
                ))}
                {/* Event markers */}
                {product.events.map((ev, i) => (
                  <ReferenceLine
                    key={i}
                    x={ev.event_month}
                    stroke={ev.detector === 'CUSUM' ? '#3498db' : ev.detector === 'LSTM-AE' ? '#e74c3c' : '#2ecc71'}
                    strokeDasharray="4 4"
                    strokeWidth={1}
                  />
                ))}
              </LineChart>
            </ResponsiveContainer>
          </div>

          {/* Event selector */}
          {product.events.length > 0 && (
            <div className="flex items-center gap-4">
              <label className="text-sm text-gray-400">Event:</label>
              <div className="flex gap-2 flex-wrap">
                {product.events.map((ev, i) => (
                  <button
                    key={i}
                    onClick={() => setSelectedEvent(i)}
                    className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-colors ${
                      i === selectedEvent
                        ? 'bg-sentinel-500/20 text-sentinel-500 border border-sentinel-500/40'
                        : 'bg-gray-800 text-gray-400 border border-gray-700 hover:border-gray-600'
                    }`}
                  >
                    {ev.event_month.slice(0, 7)} ({ev.detector})
                  </button>
                ))}
              </div>
            </div>
          )}

          {event && (
            <div className="grid grid-cols-2 gap-6">
              {/* Aspect delta bar chart */}
              <div className="bg-gray-900 border border-gray-800 rounded-xl p-6">
                <h2 className="text-sm font-medium text-gray-400 mb-4 uppercase tracking-wide">
                  Aspect Sentiment Delta
                </h2>
                <ResponsiveContainer width="100%" height={280}>
                  <BarChart
                    data={event.top_aspects.map(a => ({
                      aspect: a.aspect,
                      delta: a.delta,
                      fill: a.direction === 'deterioration' ? '#e74c3c' : '#2ecc71',
                    }))}
                    layout="vertical"
                    margin={{ left: 20 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                    <XAxis type="number" tick={{ fontSize: 11, fill: '#6b7280' }} />
                    <YAxis type="category" dataKey="aspect" tick={{ fontSize: 11, fill: '#9ca3af' }} width={90} />
                    <Tooltip contentStyle={{ backgroundColor: '#111827', border: '1px solid #374151' }} />
                    <Bar dataKey="delta" radius={[0, 4, 4, 0]}>
                      {event.top_aspects.map((a, i) => (
                        <Cell key={i} fill={a.direction === 'deterioration' ? '#e74c3c' : '#2ecc71'} />
                      ))}
                    </Bar>
                    <ReferenceLine x={0} stroke="#6b7280" strokeDasharray="3 3" />
                  </BarChart>
                </ResponsiveContainer>
              </div>

              {/* Recon error decomposition */}
              <div className="bg-gray-900 border border-gray-800 rounded-xl p-6">
                <h2 className="text-sm font-medium text-gray-400 mb-4 uppercase tracking-wide">
                  LSTM-AE Error Decomposition
                </h2>
                <ResponsiveContainer width="100%" height={280}>
                  <BarChart
                    data={event.top_aspects.filter(a => a.recon_contrib !== undefined).map(a => ({
                      aspect: a.aspect,
                      contribution: a.recon_contrib ?? 0,
                    }))}
                    layout="vertical"
                    margin={{ left: 20 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                    <XAxis type="number" tick={{ fontSize: 11, fill: '#6b7280' }} unit="%" />
                    <YAxis type="category" dataKey="aspect" tick={{ fontSize: 11, fill: '#9ca3af' }} width={90} />
                    <Tooltip contentStyle={{ backgroundColor: '#111827', border: '1px solid #374151' }} />
                    <Bar dataKey="contribution" fill="#e67e22" radius={[0, 4, 4, 0]} />
                  </BarChart>
                </ResponsiveContainer>
                <div className="mt-3 text-xs text-gray-500">
                  Agreement: <span className={
                    event.agreement === 'strong' ? 'text-green-400' :
                    event.agreement === 'partial' ? 'text-yellow-400' : 'text-red-400'
                  }>{event.agreement}</span>
                </div>
              </div>

              {/* Review quotes */}
              <div className="bg-gray-900 border border-gray-800 rounded-xl p-6 col-span-2">
                <h2 className="text-sm font-medium text-gray-400 mb-4 uppercase tracking-wide">
                  Review Evidence
                </h2>
                {event.quotes.length > 0 ? (
                  <div className="grid grid-cols-2 gap-4">
                    {event.quotes.map((q, i) => (
                      <div key={i} className="bg-gray-800/50 rounded-lg p-4 border border-gray-700/50">
                        <div className="flex items-center gap-2 mb-2">
                          <span className="text-xs px-2 py-0.5 rounded-full bg-gray-700 text-gray-300">
                            {q.aspect}
                          </span>
                          <span className="text-xs text-gray-500">
                            {'★'.repeat(Math.max(0, Math.min(5, Math.round(q.stars))))}{'☆'.repeat(Math.max(0, 5 - Math.max(0, Math.min(5, Math.round(q.stars)))))}
                          </span>
                          <span className="text-xs text-gray-600 ml-auto">{q.month}</span>
                        </div>
                        <p className="text-sm text-gray-300 leading-relaxed italic">
                          &ldquo;{q.text.slice(0, 200)}{q.text.length > 200 ? '...' : ''}&rdquo;
                        </p>
                      </div>
                    ))}
                  </div>
                ) : (
                  <p className="text-sm text-gray-500">No review quotes available for this event.</p>
                )}
              </div>
            </div>
          )}

          {/* Action items */}
          {product.action_items.length > 0 && (
            <div className="bg-gray-900 border border-gray-800 rounded-xl p-6">
              <h2 className="text-sm font-medium text-gray-400 mb-4 uppercase tracking-wide">
                Recommended Actions
              </h2>
              <div className="space-y-3">
                {product.action_items.map((item, i) => (
                  <div key={i} className="flex items-center gap-4 text-sm">
                    <span className={`w-2 h-2 rounded-full ${
                      item.severity > 0.3 ? 'bg-red-500' : item.severity > 0.15 ? 'bg-yellow-500' : 'bg-green-500'
                    }`} />
                    <span className="text-gray-300 font-medium capitalize w-28">{item.aspect}</span>
                    <span className="text-gray-400">
                      Severity: {item.severity.toFixed(3)} | Evidence: {item.evidence_strength}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </>
      )}
    </div>
  )
}
