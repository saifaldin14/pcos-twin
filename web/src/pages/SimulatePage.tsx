import { useEffect, useMemo, useState } from 'react'
import type { Data } from 'plotly.js'
import { api, fmt, type Preset, type SimulationResult } from '../lib/api'
import { Plot, palette } from '../components/Plot'
import { Empty, Slider } from '../components/Field'
import { ReportPanel } from '../components/ReportPanel'

const LEVERS = [
  { key: 'lifestyle', name: 'Weight-loss target', min: 0, max: 0.15, step: 0.01, unit: '× weight' },
  { key: 'metformin', name: 'Metformin', min: 0, max: 2000, step: 500, unit: 'mg/day' },
  { key: 'inositol', name: 'Myo-inositol', min: 0, max: 4, step: 1, unit: 'g/day' },
  { key: 'letrozole', name: 'Letrozole (days 3–7)', min: 0, max: 7.5, step: 2.5, unit: 'mg/day' },
  { key: 'glp1', name: 'GLP-1 receptor agonist', min: 0, max: 1, step: 0.25, unit: '× dose' },
  { key: 'cocp', name: 'Combined oral contraceptive', min: 0, max: 1, step: 1, unit: '' },
  { key: 'gnrh_antagonist', name: 'Low-dose GnRH antagonist', min: 0, max: 1, step: 0.25, unit: '× dose' },
] as const

export function SimulatePage({ presets }: { presets: Preset[] }) {
  const [preset, setPreset] = useState('healthy')
  const [regimen, setRegimen] = useState<Record<string, number>>({})
  const [treatment, setTreatment] = useState(84)
  const [result, setResult] = useState<SimulationResult | null>(null)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)

  const run = async () => {
    setBusy(true)
    setErr(null)
    try {
      const active = Object.fromEntries(Object.entries(regimen).filter(([, v]) => v > 0))
      setResult(await api.simulate({
        preset, days: treatment + 84, burn_in: 150, treatment_days: treatment,
        regimen: Object.keys(active).length ? active : null, points_per_day: 4,
      }))
    } catch (e) { setErr(String(e)) } finally { setBusy(false) }
  }

  useEffect(() => { void run() }, [])  // eslint-disable-line react-hooks/exhaustive-deps

  const figures = useMemo(() => result ? buildFigures(result, treatment) : null, [result, treatment])
  const anyDrug = Object.values(regimen).some((v) => v > 0)

  return (
    <>
      <header className="page-head">
        <h2>Simulate a scenario</h2>
        <p>Each run starts from the scenario’s own long-run state, applies the regimen for the treatment
          period and then follows the twin for 12 weeks after everything stops.</p>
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
          <div className="group">
            <p className="label-head">Regimen</p>
            {LEVERS.map((l) => (
              <Slider key={l.key} name={l.name} value={regimen[l.key] ?? 0} min={l.min} max={l.max}
                step={l.step} unit={l.unit} onChange={(v) => setRegimen((r) => ({ ...r, [l.key]: v }))} />
            ))}
            <Slider name="Treatment length" value={treatment} min={28} max={168} step={14} unit="days"
              onChange={setTreatment} />
          </div>
          <div className="row">
            <button className="btn" onClick={run} disabled={busy}>{busy ? 'Simulating…' : 'Run simulation'}</button>
            {anyDrug && <button className="btn ghost" onClick={() => setRegimen({})}>Clear regimen</button>}
          </div>
          {err && <p className="error">{err}</p>}
        </aside>
        <section>
          {!result && !busy && <Empty title="No simulation yet">Pick a scenario and run it to see the cycle.</Empty>}
          {result && figures && (
            <>
              <div className="verdict">
                {result.cycles.follow_up ? (
                  <>
                    <Stat label="ovulations on treatment" value={String(result.cycles.treatment.n_ovulations)} />
                    <Stat label="ovulations in follow-up" value={String(result.cycles.follow_up.n_ovulations)} />
                  </>
                ) : (
                  <Stat label={`ovulations in ${Math.round(result.t[result.t.length - 1])} days`} value={String(result.cycles.all.n_ovulations)} />
                )}
                <Stat label="mean cycle length" value={result.cycles.all.mean_cycle_length ? `${fmt(result.cycles.all.mean_cycle_length, 1)} d` : 'no cycles'} />
                <Stat label="mean free testosterone" value={`${fmt(result.summary.free_T, 1)} pg/mL`} />
                <Stat label="mean AMH" value={`${fmt(result.summary.AMH, 1)} ng/mL`} />
              </div>
              {figures.map((f) => (
                <figure className="figure" key={f.title}>
                  <Plot data={f.data} height={f.height}
                    layout={{ yaxis: { title: { text: f.y } }, xaxis: { title: { text: 'day' } }, shapes: f.shapes, ...('extra' in f ? f.extra : {}) }} />
                  <figcaption>{f.title}</figcaption>
                </figure>
              ))}
              <ReportPanel kind="simulation" payload={{ scenario: result.scenario, regimen: result.regimen, cycles: result.cycles, summary: result.summary }} />
            </>
          )}
        </section>
      </div>
    </>
  )
}

function Stat({ label, value }: { label: string; value: string }) {
  return <div className="stat"><b>{value}</b><small>{label}</small></div>
}

function buildFigures(r: SimulationResult, treatment: number) {
  const t = r.t
  const s = r.series
  const hasDrug = Object.keys(r.regimen).length > 0
  const shapes = hasDrug ? [{
    type: 'rect' as const, xref: 'x' as const, yref: 'paper' as const, x0: 0, x1: treatment, y0: 0, y1: 1,
    fillcolor: palette.gold, opacity: 0.08, line: { width: 0 },
  }] : []
  const ov = r.cycles.all.ovulation_days
  const ovMarks: Data = { x: ov, y: ov.map(() => 0), type: 'scatter', mode: 'markers', name: 'ovulation',
    marker: { symbol: 'triangle-up', size: 10, color: palette.ovul } }
  const line = (y: number[], name: string, color: string, extra: Partial<Data> = {}): Data =>
    ({ x: t, y, name, type: 'scatter', mode: 'lines', line: { color, width: 1.8 }, ...extra } as Data)
  return [
    { title: 'Gonadotropins. Shaded band: treatment period; triangles: ovulations (P4 above 3 ng/mL).', y: 'IU/L', height: 280, shapes,
      data: [line(s.LH, 'LH', palette.anov), line(s.FSH, 'FSH', palette.blue), ovMarks] },
    { title: 'Ovarian steroids.', y: 'E2 pg/mL · P4 ng/mL ×20', height: 260, shapes,
      data: [line(s.E2, 'oestradiol', palette.plum), line(s.P4.map((v) => v * 20), 'progesterone ×20', palette.gold)] },
    { title: 'Follicles: lead follicle diameter and follicles of 2–9 mm per ovary (PCOM threshold 20).', y: 'mm · count', height: 260,
      shapes: [...shapes, { type: 'line' as const, xref: 'paper' as const, x0: 0, x1: 1, y0: 20, y1: 20, line: { color: palette.anov, dash: 'dot' as const, width: 1 } }],
      data: [line(s.lead_follicle_mm, 'lead follicle (mm)', palette.ink), line(s.AFC_per_ovary, 'follicles per ovary', palette.anov)] },
    { title: 'Androgens and binding.', y: 'pg/mL · nmol/L', height: 260, shapes,
      data: [line(s.free_T, 'free testosterone (pg/mL)', palette.anov), line(s.SHBG, 'SHBG (nmol/L)', palette.blue),
        line(s.AMH, 'AMH (ng/mL)', palette.plum)] },
    { title: 'Body weight (left axis) and fasting insulin (right axis).', y: 'kg', height: 240, shapes,
      data: [line(s.weight, 'weight (kg)', palette.ink), line(s.insulin, 'fasting insulin (µU/mL)', palette.gold, { yaxis: 'y2' })],
      extra: { yaxis2: { overlaying: 'y' as const, side: 'right' as const, showgrid: false, title: { text: 'insulin µU/mL' } } } },
  ]
}
