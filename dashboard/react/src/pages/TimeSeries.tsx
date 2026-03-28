// Page 2 — Sentiment time series with drift markers
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid,
  Tooltip, ReferenceLine, ResponsiveContainer, Legend,
} from 'recharts'

// Placeholder data — replace with CSV fetch from dashboard/data/
const DATA = Array.from({ length: 24 }, (_, i) => ({
  month: `2023-${String(i % 12 + 1).padStart(2, '0')}`,
  sentiment: +(Math.random() * 0.4 + 0.5).toFixed(3),
}))

const DRIFT_MONTHS = ['2023-04', '2023-11']

export default function TimeSeries() {
  return (
    <div>
      <h1 className="text-2xl font-semibold mb-6">Time Series &amp; Drift Markers</h1>
      <div className="bg-gray-900 border border-gray-800 rounded-xl p-6">
        <ResponsiveContainer width="100%" height={360}>
          <LineChart data={DATA} margin={{ top: 10, right: 20, left: 0, bottom: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
            <XAxis dataKey="month" tick={{ fontSize: 11, fill: '#6b7280' }} />
            <YAxis domain={[0, 1]} tick={{ fontSize: 11, fill: '#6b7280' }} />
            <Tooltip
              contentStyle={{ backgroundColor: '#111827', border: '1px solid #374151' }}
              labelStyle={{ color: '#e5e7eb' }}
            />
            <Legend />
            <Line type="monotone" dataKey="sentiment" stroke="#0ea5e9" dot={false} strokeWidth={2} />
            {DRIFT_MONTHS.map((m) => (
              <ReferenceLine key={m} x={m} stroke="#f59e0b" strokeDasharray="4 2" label={{ value: 'drift', fill: '#f59e0b', fontSize: 10 }} />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  )
}
