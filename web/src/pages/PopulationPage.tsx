import { useEffect, useState } from 'react'
import type { Data } from 'plotly.js'
import { api, fmt } from '../lib/api'
import { Empty } from '../components/Field'
import { Plot, palette } from '../components/Plot'

type Q = { q05: number; q25: number; q50: number; q75: number; q95: number }
interface Summary {
  n_valid: number; effective_sample_size: number; prevalence_weighted: number; prevalence_unweighted: number
  ovulatory_fraction_weighted: number; phenotype_counts: Record<string, number>
  phenotype_weighted_share: Record<string, number>; median_AMH_by_phenotype: Record<string, number>
  fit_prior: Record<string, { model: Q; nhanes: Q }>; fit_calibrated: Record<string, { model: Q; nhanes: Q }>
  hyperandrogenism_threshold_free_T: number
}

const UNITS: Record<string, string> = { T: 'ng/mL', SHBG: 'nmol/L', AMH: 'ng/mL', LH: 'IU/L', FSH: 'IU/L',
  insulin: 'µU/mL', BMI: 'kg/m²', free_T: 'pg/mL', E2: 'pg/mL', glucose: 'mg/dL' }

export function PopulationPage() {
  const [s, setS] = useState<Summary | null>(null)
  const [err, setErr] = useState<string | null>(null)
  useEffect(() => { api.population().then((d) => setS(d as unknown as Summary)).catch((e) => setErr(String(e))) }, [])
  if (err) return <><Head /><Empty title="Virtual population not built">Run <code>python scripts/build_vpop.py</code> to simulate and calibrate it. ({err})</Empty></>
  if (!s) return <Head />
  const vars = Object.keys(s.fit_calibrated)
  const box = (key: 'fit_prior' | 'fit_calibrated', who: 'model' | 'nhanes', name: string, color: string, offset: number): Data => ({
    type: 'scatter', mode: 'markers', name,
    x: vars.map((_, i) => i + offset),
    y: vars.map((v) => Math.log10(Math.max(s[key][v][who].q50, 1e-3))),
    error_y: { type: 'data', symmetric: false, color, thickness: 1.5, width: 0,
      array: vars.map((v) => Math.log10(s[key][v][who].q95) - Math.log10(s[key][v][who].q50)),
      arrayminus: vars.map((v) => Math.log10(s[key][v][who].q50) - Math.log10(Math.max(s[key][v][who].q05, 1e-3))) },
    marker: { color, size: 8, symbol: who === 'nhanes' ? 'diamond' : 'circle' },
    hovertemplate: '%{text}<extra></extra>',
    text: vars.map((v) => `${v}: median ${fmt(s[key][v][who].q50)} ${UNITS[v] ?? ''}`),
  })
  return (
    <>
      <Head />
      <div className="verdict">
        <div className="stat"><b>{s.n_valid}</b><small>virtual women simulated</small></div>
        <div className="stat"><b>{fmt(s.effective_sample_size, 0)}</b><small>effective size after raking</small></div>
        <div className="stat"><b>{fmt(s.prevalence_weighted * 100, 1)}%</b><small>emergent Rotterdam PCOS (weighted)</small></div>
        <div className="stat"><b>{fmt(s.ovulatory_fraction_weighted * 100, 0)}%</b><small>sustain ovulation</small></div>
      </div>
      <figure className="figure">
        <Plot height={340} data={[box('fit_prior', 'model', 'prior population', palette.ink3, -0.18),
          box('fit_calibrated', 'model', 'calibrated population', palette.ovul, 0),
          box('fit_calibrated', 'nhanes', 'NHANES 2021–2023', palette.anov, 0.18)]}
          layout={{ hovermode: 'closest', xaxis: { tickmode: 'array', tickvals: vars.map((_, i) => i), ticktext: vars,
            range: [-0.6, vars.length - 0.4], showline: false },
            yaxis: { title: { text: 'log10 value (median, 5th–95th centile)' } } }} />
        <figcaption>Survey-weighted NHANES women aged 20–44 with a period in the past year and no hormonal medication,
          against the virtual population before and after raking to NHANES quantile bins.</figcaption>
      </figure>
      <div className="grid-2">
        <table className="data">
          <thead><tr><th>Rotterdam phenotype</th><th>Virtual women</th><th>Weighted share</th><th>Median AMH (ng/mL)</th></tr></thead>
          <tbody>
            {['A', 'B', 'C', 'D'].map((ph) => (
              <tr key={ph}><td>{ph}</td><td className="num">{s.phenotype_counts[ph] ?? 0}</td>
                <td className="num">{fmt((s.phenotype_weighted_share[ph] ?? 0) * 100, 1)}%</td>
                <td className="num">{fmt(s.median_AMH_by_phenotype[ph])}</td></tr>
            ))}
          </tbody>
        </table>
        <p className="note">Hyperandrogenism is free testosterone above the NHANES 95th centile
          ({fmt(s.hyperandrogenism_threshold_free_T)} pg/mL); polycystic morphology is at least 20 follicles per
          ovary; oligo-anovulation is fewer than two ovulations in 90 days. Prevalence and phenotypes are model
          outputs, not calibration targets.</p>
      </div>
    </>
  )
}

function Head() {
  return (
    <header className="page-head">
      <h2>Virtual population</h2>
      <p>Patient parameters drawn from their priors, body size drawn from NHANES, then reweighted by survey raking so
        each hormone, insulin and BMI distribution matches the 2021–2023 survey.</p>
    </header>
  )
}
