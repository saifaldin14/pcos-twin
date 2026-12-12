import { useMemo } from 'react'

/**
 * Schematic potential landscape with an ovulatory well (left) and an anovulatory well
 * (right). The barrier sits at the patient's basin boundary: a lock-in of 0 places the
 * patient in the ovulatory well, 1 in a landscape where only the anovulatory well remains.
 * The curve is illustrative; its only data inputs are the lock-in score and the regime.
 */
export function BasinLandscape({ lockIn, regime }: { lockIn: number; regime: string }) {
  const w = 640
  const h = 220
  const { path, ballX, ballY, barrierX } = useMemo(() => {
    const L = Math.min(Math.max(lockIn, 0), 1)
    const depthOv = 1 - 0.85 * L
    const depthAn = 0.25 + 0.75 * L
    const barrier = 0.25 + 0.5 * (1 - L)
    const V = (x: number) => {
      const a = -depthOv * Math.exp(-((x - 0.2) ** 2) / 0.012)
      const b = -depthAn * Math.exp(-((x - 0.8) ** 2) / 0.02)
      const c = 0.35 * Math.exp(-((x - barrier) ** 2) / 0.004)
      return a + b + c + 0.6 * (x - 0.5) ** 2
    }
    const pts: [number, number][] = []
    let min = Infinity
    let max = -Infinity
    for (let i = 0; i <= 200; i++) {
      const x = i / 200
      const y = V(x)
      pts.push([x, y])
      min = Math.min(min, y)
      max = Math.max(max, y)
    }
    const sx = (x: number) => 24 + x * (w - 48)
    const sy = (y: number) => 24 + ((y - min) / (max - min || 1)) * -(h - 60) + (h - 36)
    const d = pts.map(([x, y], i) => `${i ? 'L' : 'M'}${sx(x).toFixed(1)},${sy(y).toFixed(1)}`).join(' ')
    const own = regime === 'ovulatory' ? 0.2 : 0.8
    return { path: d, ballX: sx(own), ballY: sy(V(own)) - 11, barrierX: sx(barrier) }
  }, [lockIn, regime])
  const ballColor = regime === 'ovulatory' ? 'var(--ovul)' : 'var(--anov)'
  return (
    <svg viewBox={`0 0 ${w} ${h}`} role="img" aria-label={`Basin landscape, lock-in ${lockIn.toFixed(2)}, regime ${regime}`}
      style={{ width: '100%', maxWidth: 720, display: 'block' }}>
      <defs>
        <linearGradient id="ground" x1="0" x2="1">
          <stop offset="0" stopColor="var(--ovul-soft)" />
          <stop offset="1" stopColor="var(--anov-soft)" />
        </linearGradient>
      </defs>
      <path d={`${path} L${w - 24},${h} L24,${h} Z`} fill="url(#ground)" />
      <path d={path} fill="none" stroke="var(--ink)" strokeWidth={2} />
      <line x1={barrierX} x2={barrierX} y1={14} y2={h - 8} stroke="var(--gold)" strokeDasharray="3 4" />
      <text x={barrierX + 6} y={24} fontSize={11} fill="var(--ink-2)">basin boundary</text>
      <text x={36} y={h - 10} fontSize={12} fill="var(--ovul)" fontWeight={600}>ovulatory cycle</text>
      <text x={w - 36} y={h - 10} fontSize={12} fill="var(--anov)" fontWeight={600} textAnchor="end">anovulatory attractor</text>
      <circle cx={ballX} cy={ballY} r={10} fill={ballColor} stroke="var(--paper)" strokeWidth={2}>
        <animate attributeName="cy" from={ballY - 40} to={ballY} dur="0.7s" fill="freeze"
          calcMode="spline" keySplines="0.22 1 0.36 1" keyTimes="0;1" />
      </circle>
    </svg>
  )
}
