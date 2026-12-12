import { useState } from 'react'
import { fmt, runJob, type LockInResult } from '../lib/api'
import { BasinLandscape } from '../components/BasinLandscape'
import { Empty } from '../components/Field'
import { ReportPanel } from '../components/ReportPanel'

interface TwinResult {
  posterior: {
    summary: Record<string, { q05: number; median: number; q95: number; reference: number; prior_shrinkage: number }>
    ovulatory_probability: number
    observed: Record<string, number>
    diagnostics: { num_samples: number; divergences: number }
  }
  predictive: { n: number; ovulatory_fraction?: number; labs?: Record<string, { q05: number; median: number; q95: number }> }
  lock_in: LockInResult | null
}

const LAB_FIELDS = [
  { key: 'T', label: 'Total testosterone', unit: 'ng/mL', value: 0.62 },
  { key: 'SHBG', label: 'SHBG', unit: 'nmol/L', value: 31 },
  { key: 'AMH', label: 'AMH', unit: 'ng/mL', value: 8.5 },
  { key: 'LH', label: 'LH', unit: 'IU/L', value: 11 },
  { key: 'FSH', label: 'FSH', unit: 'IU/L', value: 5.2 },
  { key: 'insulin', label: 'Fasting insulin', unit: 'µU/mL', value: 16 },
  { key: 'glucose', label: 'Fasting glucose', unit: 'mg/dL', value: 92 },
  { key: 'AFC_per_ovary', label: 'Follicles per ovary', unit: 'count', value: 24 },
]

const PARAM_LABELS: Record<string, string> = {
  fb_gain: 'steroid feedback gain', n_pool: 'recruitable follicle pool', theta_FSH: 'FSH threshold',
  amh_per_follicle: 'AMH per follicle', T_adrenal: 'adrenal testosterone', theca_activity: 'theca activity',
  gamma_ins_theca: 'theca insulin sensitivity', SHBG_max: 'hepatic SHBG capacity', S_I: 'insulin sensitivity',
  beta: 'insulin secretion',
}

export function TwinPage() {
  const [labs, setLabs] = useState<Record<string, string>>(
    Object.fromEntries(LAB_FIELDS.map((f) => [f.key, String(f.value)])))
  const [weight, setWeight] = useState('82')
  const [height, setHeight] = useState('1.64')
  const [cycles, setCycles] = useState<'irregular' | 'regular' | 'unknown'>('irregular')
  const [result, setResult] = useState<TwinResult | null>(null)
  const [status, setStatus] = useState<string | null>(null)
  const [err, setErr] = useState<string | null>(null)

  const run = async () => {
    setErr(null)
    setResult(null)
    const parsed = Object.fromEntries(Object.entries(labs).filter(([, v]) => v.trim() !== '').map(([k, v]) => [k, Number(v)]))
    try {
      setStatus('Identifying twin')
      setResult(await runJob<TwinResult>('twin', {
        labs: parsed, weight_kg: Number(weight), height_m: Number(height),
        regular_cycles: cycles === 'unknown' ? null : cycles === 'regular', num_samples: 600, n_predictive: 12,
      }, (s) => setStatus(`Sampling posterior, re-simulating draws, scoring lock-in (${s})`)))
    } catch (e) { setErr(String(e)) } finally { setStatus(null) }
  }

  return (
    <>
      <header className="page-head">
        <h2>Build a twin from labs</h2>
        <p>Bayesian identification of the ten patient-level parameters from one set of routine labs, then a
          full-model re-simulation of posterior draws. The example values describe a synthetic woman, not a patient.</p>
      </header>
      <div className="layout">
        <aside className="controls">
          <div className="group">
            <p className="label-head">Labs (single visit, any cycle day)</p>
            <div className="fields-2">
              {LAB_FIELDS.map((f) => (
                <label key={f.key}>{f.label} <small>({f.unit})</small>
                  <input type="number" step="any" value={labs[f.key]} onChange={(e) => setLabs((l) => ({ ...l, [f.key]: e.target.value }))} />
                </label>
              ))}
            </div>
          </div>
          <div className="group">
            <p className="label-head">Body and cycles</p>
            <div className="fields-2">
              <label>Weight (kg)<input type="number" value={weight} onChange={(e) => setWeight(e.target.value)} /></label>
              <label>Height (m)<input type="number" step="0.01" value={height} onChange={(e) => setHeight(e.target.value)} /></label>
            </div>
            <select value={cycles} onChange={(e) => setCycles(e.target.value as typeof cycles)}>
              <option value="irregular">Irregular or absent cycles</option>
              <option value="regular">Regular cycles</option>
              <option value="unknown">Cycle pattern unknown</option>
            </select>
          </div>
          <button className="btn" onClick={run} disabled={!!status}>{status ? 'Working…' : 'Identify twin'}</button>
          {status && <p className="note">{status}</p>}
          {err && <p className="error">{err}</p>}
        </aside>
        <section>
          {!result && !status && <Empty title="No twin yet">Enter labs and press Identify twin. Blank fields are treated as unmeasured.</Empty>}
          {result && (
            <>
              <div className="verdict">
                <div className="stat"><b>{fmt(result.posterior.ovulatory_probability * 100, 0)}%</b><small>posterior probability of sustained ovulation</small></div>
                <div className="stat"><b>{result.predictive.ovulatory_fraction !== undefined ? `${fmt(result.predictive.ovulatory_fraction * 100, 0)}%` : '—'}</b><small>of {result.predictive.n} full-model draws ovulate</small></div>
                {result.lock_in && <div className="stat"><b>{fmt(result.lock_in.lock_in, 2)}</b><small>lock-in at posterior median</small></div>}
              </div>
              {result.lock_in && <figure className="figure"><BasinLandscape lockIn={result.lock_in.lock_in} regime={result.lock_in.regime} />
                <figcaption>Schematic landscape for the posterior-median twin.</figcaption></figure>}
              <table className="data">
                <thead><tr><th>Mechanism</th><th>Posterior median</th><th>90% interval</th><th>Reference woman</th><th>Learned from data</th></tr></thead>
                <tbody>
                  {Object.entries(result.posterior.summary).map(([k, v]) => (
                    <tr key={k}>
                      <td>{PARAM_LABELS[k] ?? k}</td>
                      <td className="num">{fmt(v.median, 3)}</td>
                      <td className="num">{fmt(v.q05, 3)} – {fmt(v.q95, 3)}</td>
                      <td className="num">{fmt(v.reference, 3)}</td>
                      <td className="num">{fmt(Math.max(v.prior_shrinkage, 0) * 100, 0)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="note">“Learned from data” is the reduction of the posterior SD relative to the prior SD on log scale.
                Sampler: {result.posterior.diagnostics.num_samples} draws, {result.posterior.diagnostics.divergences} divergent transitions.</p>
              {result.predictive.labs && (
                <table className="data" style={{ marginTop: '2rem' }}>
                  <thead><tr><th>Observable</th><th>Entered</th><th>Twin (cycle mean), median</th><th>90% interval</th></tr></thead>
                  <tbody>
                    {['T', 'SHBG', 'AMH', 'LH', 'FSH', 'insulin', 'glucose', 'AFC_per_ovary'].map((k) => {
                      const p = result.predictive.labs?.[k]
                      return p ? (
                        <tr key={k}><td>{k}</td><td className="num">{fmt(result.posterior.observed[k])}</td>
                          <td className="num">{fmt(p.median)}</td><td className="num">{fmt(p.q05)} – {fmt(p.q95)}</td></tr>) : null
                    })}
                  </tbody>
                </table>
              )}
              <ReportPanel kind="twin" payload={result} />
            </>
          )}
        </section>
      </div>
    </>
  )
}
