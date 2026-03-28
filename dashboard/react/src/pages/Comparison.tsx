// Page 4 — Model comparison: PELT vs CUSUM vs BOCPD vs LSTM-AE

const MODELS = [
  { name: 'PELT',    precision: 0.82, recall: 0.78, f1: 0.80 },
  { name: 'CUSUM',   precision: 0.75, recall: 0.81, f1: 0.78 },
  { name: 'BOCPD',   precision: 0.79, recall: 0.74, f1: 0.76 },
  { name: 'LSTM-AE', precision: 0.88, recall: 0.85, f1: 0.86 },
]

function bar(value: number) {
  return (
    <div className="flex items-center gap-2">
      <div className="flex-1 bg-gray-800 rounded-full h-2">
        <div className="bg-sentinel-500 h-2 rounded-full" style={{ width: `${value * 100}%` }} />
      </div>
      <span className="text-xs w-10 text-right text-gray-400">{value.toFixed(2)}</span>
    </div>
  )
}

export default function Comparison() {
  return (
    <div>
      <h1 className="text-2xl font-semibold mb-6">Model Comparison</h1>
      <div className="bg-gray-900 border border-gray-800 rounded-xl overflow-hidden">
        <table className="w-full text-sm">
          <thead>
            <tr className="border-b border-gray-800 text-gray-400 uppercase text-xs tracking-wide">
              <th className="text-left px-6 py-3">Model</th>
              <th className="px-6 py-3 w-48">Precision</th>
              <th className="px-6 py-3 w-48">Recall</th>
              <th className="px-6 py-3 w-48">F1</th>
            </tr>
          </thead>
          <tbody>
            {MODELS.map((m) => (
              <tr key={m.name} className="border-b border-gray-800/50 last:border-0">
                <td className="px-6 py-4 font-medium">{m.name}</td>
                <td className="px-6 py-4">{bar(m.precision)}</td>
                <td className="px-6 py-4">{bar(m.recall)}</td>
                <td className="px-6 py-4">{bar(m.f1)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}
