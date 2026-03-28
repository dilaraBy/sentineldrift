// Page 3 — Drill into a drift event: aspect deltas + sample reviews
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer,
} from 'recharts'

const ASPECTS = [
  { aspect: 'Battery',          delta: -0.31 },
  { aspect: 'Customer Service', delta: -0.18 },
  { aspect: 'Price',            delta:  0.12 },
  { aspect: 'Design',           delta: -0.07 },
  { aspect: 'Performance',      delta:  0.04 },
]

const SAMPLE_REVIEWS = [
  'Battery life has gotten noticeably worse after the update.',
  'Support team was unhelpful when I tried to report the issue.',
  'Still good value for money despite the problems.',
]

export default function DrillDown() {
  return (
    <div className="space-y-8">
      <h1 className="text-2xl font-semibold">Drift Drill-Down</h1>

      <div className="bg-gray-900 border border-gray-800 rounded-xl p-6">
        <h2 className="text-sm font-medium text-gray-400 mb-4 uppercase tracking-wide">Aspect Sentiment Delta</h2>
        <ResponsiveContainer width="100%" height={260}>
          <BarChart data={ASPECTS} layout="vertical" margin={{ left: 20 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
            <XAxis type="number" domain={[-0.5, 0.5]} tick={{ fontSize: 11, fill: '#6b7280' }} />
            <YAxis type="category" dataKey="aspect" tick={{ fontSize: 12, fill: '#e5e7eb' }} width={110} />
            <Tooltip contentStyle={{ backgroundColor: '#111827', border: '1px solid #374151' }} />
            <Bar dataKey="delta" fill="#0ea5e9"
              label={false}
              // Colour bars by sign
              isAnimationActive={false}
            />
          </BarChart>
        </ResponsiveContainer>
      </div>

      <div className="bg-gray-900 border border-gray-800 rounded-xl p-6">
        <h2 className="text-sm font-medium text-gray-400 mb-4 uppercase tracking-wide">Sample Reviews (post-drift)</h2>
        <ul className="space-y-3">
          {SAMPLE_REVIEWS.map((r, i) => (
            <li key={i} className="text-sm text-gray-300 border-l-2 border-sentinel-500 pl-3">{r}</li>
          ))}
        </ul>
      </div>
    </div>
  )
}
