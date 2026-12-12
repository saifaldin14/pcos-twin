import { useEffect, useState } from 'react'
import { api } from '../lib/api'
import { Empty } from '../components/Field'
import { ReportPanel } from '../components/ReportPanel'

interface Bench { key: string; title: string; source: string; target: string; model: Record<string, unknown>
  rule: string; passed: boolean | null; kind: string; notes: string }

export function ValidationPage() {
  const [data, setData] = useState<{ benchmarks: Bench[]; generated: string } | null>(null)
  const [err, setErr] = useState<string | null>(null)
  useEffect(() => { api.validation().then((d) => setData(d as never)).catch((e) => setErr(String(e))) }, [])
  return (
    <>
      <header className="page-head">
        <h2>Validation</h2>
        <p>Out-of-sample comparisons with published results. None of these targets was used in calibration.</p>
      </header>
      {err && <Empty title="Validation not run">Run <code>python scripts/run_validation.py</code>. ({err})</Empty>}
      {data && (
        <>
          <p className="note">{data.benchmarks.filter((b) => b.passed).length} of {data.benchmarks.length} benchmarks pass · generated {data.generated}</p>
          <table className="data">
            <thead><tr><th>Benchmark</th><th>Published</th><th>Model</th><th>Rule</th><th>Result</th></tr></thead>
            <tbody>
              {data.benchmarks.map((b) => (
                <tr key={b.key}>
                  <td><b>{b.title}</b><br /><span className="note">{b.source} · {b.kind}</span></td>
                  <td>{b.target}</td>
                  <td><ModelCell m={b.model} />{b.notes && <p className="note">{b.notes}</p>}</td>
                  <td>{b.rule}</td>
                  <td>{b.passed === null ? <span className="tag neutral">not scored</span>
                    : b.passed ? <span className="tag ovul">pass</span> : <span className="tag anov">fail</span>}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <ReportPanel kind="validation" payload={{ benchmarks: data.benchmarks.map((b) => ({ title: b.title, passed: b.passed, target: b.target })) }} />
        </>
      )}
    </>
  )
}

function ModelCell({ m }: { m: Record<string, unknown> }) {
  const show = (v: unknown): string => typeof v === 'number'
    ? (Number.isInteger(v) ? String(v) : Math.abs(v) < 1 ? v.toFixed(3) : v.toFixed(2))
    : v && typeof v === 'object' ? Object.entries(v as Record<string, unknown>).map(([k, x]) => `${k} ${show(x)}`).join(', ')
    : String(v)
  return <span className="note" style={{ color: 'var(--ink)' }}>{Object.entries(m).map(([k, v]) => `${k.replaceAll('_', ' ')}: ${show(v)}`).join('; ')}</span>
}
