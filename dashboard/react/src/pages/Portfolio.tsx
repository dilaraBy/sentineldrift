// Page 1 — Traffic-light portfolio overview
// Reads: dashboard/data/portfolio.json  { product, status: 'green'|'amber'|'red', lastDrift }

const STATUS_COLOR: Record<string, string> = {
  green: 'bg-green-500',
  amber: 'bg-amber-400',
  red:   'bg-red-500',
}

// Placeholder rows — replace with real data fetch when backend is ready
const PLACEHOLDER = [
  { product: 'Product A', status: 'green', lastDrift: '—' },
  { product: 'Product B', status: 'amber', lastDrift: '2024-09' },
  { product: 'Product C', status: 'red',   lastDrift: '2024-11' },
]

export default function Portfolio() {
  return (
    <div>
      <h1 className="text-2xl font-semibold mb-6">Portfolio Overview</h1>
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
        {PLACEHOLDER.map((row) => (
          <div key={row.product} className="bg-gray-900 border border-gray-800 rounded-xl p-5 flex items-center gap-4">
            <span className={`w-4 h-4 rounded-full shrink-0 ${STATUS_COLOR[row.status]}`} />
            <div>
              <p className="font-medium">{row.product}</p>
              <p className="text-xs text-gray-500">Last drift: {row.lastDrift}</p>
            </div>
          </div>
        ))}
      </div>
    </div>
  )
}
