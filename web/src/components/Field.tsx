export function Slider({ name, value, min, max, step, unit, onChange }: {
  name: string; value: number; min: number; max: number; step: number; unit?: string; onChange: (v: number) => void
}) {
  return (
    <label className="field">
      <span className="name">{name}</span>
      <output>{value === 0 ? 'off' : `${value}${unit ? ` ${unit}` : ''}`}</output>
      <input type="range" min={min} max={max} step={step} value={value}
        onChange={(e) => onChange(Number(e.target.value))} />
    </label>
  )
}

export function Empty({ title, children }: { title: string; children: React.ReactNode }) {
  return <div className="empty"><strong>{title}</strong>{children}</div>
}
