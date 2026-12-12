import { useState } from 'react'
import { api, type Report } from '../lib/api'

export function ReportPanel({ kind, payload }: { kind: string; payload: unknown }) {
  const [report, setReport] = useState<Report | null>(null)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const run = async () => {
    setBusy(true)
    setErr(null)
    try { setReport(await api.report(kind, payload)) } catch (e) { setErr(String(e)) } finally { setBusy(false) }
  }
  return (
    <section>
      <div className="row">
        <button className="btn ghost" onClick={run} disabled={busy}>
          {busy ? 'Writing interpretation…' : report ? 'Regenerate interpretation' : 'Interpret this result'}
        </button>
        <span className="note">Generated only from the numbers above; every stated number is checked against them.</span>
      </div>
      {err && <p className="error">{err}</p>}
      {report && (
        <div className="report">
          {report.narrative ? (
            <>
              <p>{report.narrative}</p>
              <p className="meta">
                {report.provider} · {report.model} ·{' '}
                {report.grounded ? <span className="tag ovul">all numbers grounded</span>
                  : <span className="tag anov">unverified numbers: {report.unverified_numbers.join(', ')}</span>}
              </p>
            </>
          ) : (
            <>
              <p>{report.template}</p>
              <p className="meta">Template report{report.llm_error ? ` (language model unavailable: ${report.llm_error})` : ''}</p>
            </>
          )}
        </div>
      )}
    </section>
  )
}
