import { useState } from 'react'
import { fmt, runJob, type InterventionResult, type LockInResult, type Preset } from '../lib/api'
import { BasinLandscape } from '../components/BasinLandscape'
import { Empty } from '../components/Field'
import { Plot, palette } from '../components/Plot'
import { ReportPanel } from '../components/ReportPanel'

const REGIME_TEXT: Record<string, string> = {
  ovulatory: 'Own dynamics cycle',
  bistable: 'Two attractors coexist',
  'anovulatory-monostable': 'Anovulation is the only attractor',
}

export function TippingPage({ presets }: { presets: Preset[] }) {
  const [preset, setPreset] = useState(presets.find((p) => p.name !== 'healthy')?.name ?? 'healthy')
  const [lock, setLock] = useState<LockInResult | null>(null)
  const [search, setSearch] = useState<InterventionResult | null>(null)
  const [status, setStatus] = useState<string | null>(null)
  const [err, setErr] = useState<string | null>(null)

  const analyse = async () => {
    setErr(null)
    setLock(null)
    setSearch(null)
    try {
      setStatus('Scoring lock-in')
      const li = await runJob<LockInResult>('lockin', { preset }, (s) => setStatus(`Scoring lock-in (${s})`))
      setLock(li)
      setStatus('Searching regimens')
      const iv = await runJob<InterventionResult>('intervene', { preset, max_combo: 2 },
        (s) => setStatus(`Searching single and paired regimens (${s})`))
      setSearch(iv)
    } catch (e) { setErr(String(e)) } finally { setStatus(null) }
  }

  return (
    <>
      <header className="page-head">
        <h2>Tipping point</h2>
        <p>How strongly is this twin held in anovulation, and what is the smallest regimen that moves it
          into the ovulatory basin so that cycling continues after treatment stops?</p>
      </header>
      <div className="layout">
        <aside className="controls">
          <div className="group">
            <p className="label-head">Scenario</p>
            <select value={preset} onChange={(e) => setPreset(e.target.value)}>
              {presets.map((p) => <option key={p.name} value={p.name}>{p.label}</option>)}
            </select>
            <p className="note">{presets.find((p) => p.name === preset)?.description}</p>
          </div>
          <button className="btn" onClick={analyse} disabled={!!status}>{status ? 'Running…' : 'Analyse'}</button>
          {status && <p className="note">{status}. The search simulates about 90 regimens over 24 weeks each.</p>}
          {err && <p className="error">{err}</p>}
          <p className="note">Lock-in: mean position of the basin boundary on paths from the twin’s own state toward
            six phases of a reference ovulatory cycle (0 = already cycling, 1 = returns to anovulation from every
            tested state).</p>
        </aside>
        <section>
          {!lock && !status && <Empty title="Nothing analysed yet">Choose a PCOS scenario and press Analyse.</Empty>}
          {lock && (
            <>
              <div className="verdict">
                <div className="stat"><b>{fmt(lock.lock_in, 2)}</b><small>lock-in score</small></div>
                <div className="stat">
                  <b><span className={`tag ${lock.regime === 'ovulatory' ? 'ovul' : 'anov'}`}>{REGIME_TEXT[lock.regime] ?? lock.regime}</span></b>
                  <small>regime</small>
                </div>
                <div className="stat"><b>{fmt(lock.basin_fraction * 100, 0)}%</b><small>tested states that cycle</small></div>
              </div>
              <figure className="figure">
                <BasinLandscape lockIn={lock.lock_in} regime={lock.regime} />
                <figcaption>Schematic landscape drawn from the lock-in score: well depths and the boundary position scale
                  with the score; the shape itself is illustrative.</figcaption>
              </figure>
              <figure className="figure">
                <Plot height={260} data={[{
                  z: lock.cycling_grid.map((row) => row.map((c) => (c ? 1 : 0))),
                  x: lock.lambdas.map((l) => fmt(l, 1)),
                  y: lock.cycling_grid.map((_, i) => `phase ${i + 1}`),
                  type: 'heatmap', showscale: false, xgap: 2, ygap: 2,
                  colorscale: [[0, palette.anov], [1, palette.ovul]],
                  hovertemplate: 'λ=%{x}, %{y}: %{z}<extra></extra>',
                }]} layout={{ xaxis: { title: { text: 'λ: share of reference ovulatory state mixed in' } }, hovermode: 'closest' }} />
                <figcaption>Each cell starts the twin at (1 − λ) × its own state + λ × a reference-cycle state.
                  Green cells go on to sustained cycling.</figcaption>
              </figure>
              <ReportPanel kind="lockin" payload={lock} />
            </>
          )}
          {search && <InterventionTable search={search} />}
        </section>
      </div>
    </>
  )
}

function regimenText(r: Record<string, number>) {
  return Object.entries(r).map(([k, v]) => `${k.replace('_', ' ')} ${v}`).join(' + ')
}

function InterventionTable({ search }: { search: InterventionResult }) {
  const rows = [...search.results].sort((a, b) =>
    Number(b.tips) - Number(a.tips) || Number(b.responds) - Number(a.responds) || a.burden - b.burden).slice(0, 18)
  const minT = search.minimal_tipping
  const minR = search.minimal_response
  return (
    <section>
      <div className="verdict">
        <div className="stat"><b>{minR ? regimenText(minR.regimen) : 'none'}</b><small>lowest-burden regimen with ≥ 2 ovulations on treatment</small></div>
        <div className="stat"><b>{minT ? regimenText(minT.regimen) : 'none'}</b><small>lowest-burden regimen that tips into lasting cycles</small></div>
      </div>
      <table className="data">
        <thead><tr><th>Regimen</th><th>Burden</th><th>Ovulations on treatment</th><th>Ovulations after stop</th><th>Outcome</th></tr></thead>
        <tbody>
          {rows.map((r) => (
            <tr key={regimenText(r.regimen)} className={r === minT ? 'hl' : ''}>
              <td>{regimenText(r.regimen)}</td>
              <td className="num">{fmt(r.burden, 2)}</td>
              <td className="num">{r.on_treatment_ovulations}</td>
              <td className="num">{r.follow_up_ovulations}</td>
              <td>{r.tips ? <span className="tag ovul">tips</span> : r.responds ? <span className="tag neutral">responds while on</span> : <span className="tag anov">no response</span>}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="note">{search.results.length} regimens simulated for {search.treatment_days} days with {search.follow_up_days} days
        of follow-up. Burden is an ordinal research score, not a clinical cost.</p>
      <ReportPanel kind="intervention" payload={search} />
    </section>
  )
}
