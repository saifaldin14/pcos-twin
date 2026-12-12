import { useEffect, useState } from 'react'
import { api, type Preset } from './lib/api'
import { SimulatePage } from './pages/SimulatePage'
import { TippingPage } from './pages/TippingPage'
import { TwinPage } from './pages/TwinPage'
import { PopulationPage } from './pages/PopulationPage'
import { ValidationPage } from './pages/ValidationPage'

const PAGES = [
  { key: 'simulate', label: 'Simulate' },
  { key: 'tipping', label: 'Tipping point' },
  { key: 'twin', label: 'Twin from labs' },
  { key: 'population', label: 'Population' },
  { key: 'validation', label: 'Validation' },
] as const
type PageKey = (typeof PAGES)[number]['key']

export default function App() {
  const [page, setPage] = useState<PageKey>(() => (location.hash.slice(1) as PageKey) || 'simulate')
  const [presets, setPresets] = useState<Preset[]>([])
  const [health, setHealth] = useState<{ ok: boolean; text: string }>({ ok: false, text: 'connecting…' })
  const [disclaimer, setDisclaimer] = useState('')

  useEffect(() => {
    api.health().then((h) => { setHealth({ ok: true, text: `engine ${h.version}` }); setDisclaimer(h.disclaimer) })
      .catch(() => setHealth({ ok: false, text: 'engine offline' }))
    api.presets().then((p) => setPresets(p.presets)).catch(() => undefined)
  }, [])
  useEffect(() => { if (location.hash.slice(1) !== page) location.hash = page }, [page])
  useEffect(() => {
    const onHash = () => {
      const key = location.hash.slice(1) as PageKey
      if (PAGES.some((p) => p.key === key)) setPage(key)
    }
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [])

  return (
    <div className="shell">
      <nav className="rail" aria-label="Sections">
        <div className="brand">
          <h1>PCOS tipping&#8209;point twin</h1>
          <p>Mechanistic digital twin for research on ovulatory lock-in</p>
        </div>
        <div className="nav">
          {PAGES.map((p, i) => (
            <button key={p.key} aria-current={page === p.key ? 'page' : undefined} onClick={() => setPage(p.key)}>
              <span>{['i', 'ii', 'iii', 'iv', 'v'][i]}</span>{p.label}
            </button>
          ))}
        </div>
        <div className="rail-foot">
          <span className="status"><i className={`dot ${health.ok ? 'ok' : 'bad'}`} />{health.text}</span>
        </div>
      </nav>
      <main key={page}>
        {page === 'simulate' && (presets.length ? <SimulatePage presets={presets} /> : <p className="note">Loading scenarios…</p>)}
        {page === 'tipping' && (presets.length ? <TippingPage presets={presets} /> : <p className="note">Loading scenarios…</p>)}
        {page === 'twin' && <TwinPage />}
        {page === 'population' && <PopulationPage />}
        {page === 'validation' && <ValidationPage />}
        <p className="disclaimer">{disclaimer || 'Research prototype. Not for clinical use.'}</p>
      </main>
    </div>
  )
}
