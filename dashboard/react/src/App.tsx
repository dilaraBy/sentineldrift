import { Routes, Route, NavLink } from 'react-router-dom'
import Portfolio from './pages/Portfolio'
import TimeSeries from './pages/TimeSeries'
import DrillDown from './pages/DrillDown'
import Comparison from './pages/Comparison'
import Explainability from './pages/Explainability'

const NAV = [
  { to: '/',                label: 'Portfolio' },
  { to: '/timeseries',      label: 'Time Series' },
  { to: '/drilldown',       label: 'Drill Down' },
  { to: '/comparison',      label: 'Model Comparison' },
  { to: '/explainability',  label: 'Explainability' },
]

export default function App() {
  return (
    <div className="min-h-screen bg-gray-950 text-gray-100 flex">
      {/* Sidebar */}
      <nav className="w-56 shrink-0 bg-gray-900 border-r border-gray-800 flex flex-col p-4 gap-1">
        <div className="mb-6">
          <span className="text-lg font-semibold text-sentinel-500">📡 SentinelDrift</span>
        </div>
        {NAV.map(({ to, label }) => (
          <NavLink
            key={to}
            to={to}
            end={to === '/'}
            className={({ isActive }) =>
              `px-3 py-2 rounded-md text-sm transition-colors ${
                isActive
                  ? 'bg-sentinel-500/20 text-sentinel-500 font-medium'
                  : 'text-gray-400 hover:text-gray-100 hover:bg-gray-800'
              }`
            }
          >
            {label}
          </NavLink>
        ))}
      </nav>

      {/* Main content */}
      <main className="flex-1 p-8 overflow-auto">
        <Routes>
          <Route path="/"           element={<Portfolio />} />
          <Route path="/timeseries" element={<TimeSeries />} />
          <Route path="/drilldown"  element={<DrillDown />} />
          <Route path="/comparison" element={<Comparison />} />
          <Route path="/explainability" element={<Explainability />} />
        </Routes>
      </main>
    </div>
  )
}
