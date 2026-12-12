export type Dict<T = number> = Record<string, T>

export interface Preset { name: string; label: string; description: string; overrides: Dict }
export interface Lever {
  key: string; label: string; param: string; levels: number[]; burdens: number[]; unit: string
}
export interface CycleSummary {
  n_ovulations: number; ovulation_days: number[]; cycle_lengths: number[]
  mean_cycle_length: number | null; ovulatory: boolean; window: [number, number]
}
export interface SimulationResult {
  scenario: string; regimen: Dict; t: number[]; series: Record<string, number[]>; summary: Dict
  cycles: { all: CycleSummary; treatment: CycleSummary; follow_up: CycleSummary | null }
  disclaimer: string
}
export interface LockInResult {
  lock_in: number; regime: string; lambda_star: number[]; basin_fraction: number
  own_attractor_ovulatory: boolean; own_ovulations: number; lambdas: number[]; cycling_grid: boolean[][]
}
export interface RegimenResult {
  regimen: Dict; burden: number; on_treatment_ovulations: number; follow_up_ovulations: number
  responds: boolean; tips: boolean; ovulation_days: number[]
}
export interface InterventionResult {
  baseline_ovulations: number; treatment_days: number; follow_up_days: number
  results: RegimenResult[]; minimal_response: RegimenResult | null; minimal_tipping: RegimenResult | null
}
export interface Job<T> { id: string; kind: string; status: 'queued' | 'running' | 'done' | 'failed'; result: T | null; error: string | null }
export interface Report {
  kind: string; facts: Dict<unknown>; template: string; narrative: string | null; provider: string | null
  model: string | null; grounded: boolean | null; unverified_numbers: string[]; llm_error?: string; disclaimer: string
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, { headers: { 'Content-Type': 'application/json' }, ...init })
  if (!res.ok) {
    let detail = res.statusText
    try { detail = JSON.stringify((await res.json()).detail ?? detail) } catch { /* keep status text */ }
    throw new Error(`${res.status}: ${detail}`)
  }
  return res.json() as Promise<T>
}

export const api = {
  health: () => request<{ status: string; version: string; disclaimer: string }>('/api/health'),
  presets: () => request<{ presets: Preset[] }>('/api/presets'),
  levers: () => request<{ levers: Lever[] }>('/api/levers'),
  params: () => request<{ parameters: Array<Record<string, unknown>> }>('/api/params'),
  simulate: (body: unknown) => request<SimulationResult>('/api/simulate', { method: 'POST', body: JSON.stringify(body) }),
  submit: (kind: 'lockin' | 'intervene' | 'twin', body: unknown) =>
    request<{ id: string; status: string }>(`/api/${kind}`, { method: 'POST', body: JSON.stringify(body) }),
  job: <T,>(id: string) => request<Job<T>>(`/api/jobs/${id}`),
  population: () => request<Record<string, unknown>>('/api/population'),
  validation: () => request<Record<string, unknown>>('/api/validation'),
  report: (kind: string, payload: unknown) =>
    request<Report>('/api/report', { method: 'POST', body: JSON.stringify({ kind, payload }) }),
}

export async function runJob<T>(kind: 'lockin' | 'intervene' | 'twin', body: unknown,
  onStatus?: (s: string) => void): Promise<T> {
  const { id } = await api.submit(kind, body)
  for (;;) {
    await new Promise((r) => setTimeout(r, 1200))
    const j = await api.job<T>(id)
    onStatus?.(j.status)
    if (j.status === 'done') return j.result as T
    if (j.status === 'failed') throw new Error(j.error ?? 'job failed')
  }
}

export const fmt = (x: number | null | undefined, d = 2) =>
  x === null || x === undefined || Number.isNaN(x) ? '—' : Number(x).toFixed(d)
