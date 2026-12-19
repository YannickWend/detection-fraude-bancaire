import { useState } from 'react'

/**
 * Courbes simples en SVG avec réticule + infobulle au survol.
 * series : [{ key, label, color, values: [number|null] }], x : [string]
 */
export default function LineChart({ x, series, yMax = 1, yFormat = v => v.toFixed(2), height = 260, ariaLabel, xFormat = v => v }) {
  const [hover, setHover] = useState(null)
  const W = 760, H = height, m = { t: 16, r: 92, b: 44, l: 48 }
  const iw = W - m.l - m.r, ih = H - m.t - m.b
  const sx = i => m.l + (x.length === 1 ? iw / 2 : (i * iw) / (x.length - 1))
  const sy = v => m.t + ih - (v / yMax) * ih
  const ticks = [0, 0.25, 0.5, 0.75, 1].map(f => f * yMax)
  const step = Math.ceil(x.length / 11)

  // étiquettes directes en fin de courbe, écartées d'au moins 14 px pour ne pas se chevaucher
  const labelY = {}
  series.map(s => { const i = s.values.map(v => v != null).lastIndexOf(true); return { k: s.key, y: i < 0 ? null : sy(s.values[i]) } })
    .filter(l => l.y != null).sort((a, b) => a.y - b.y)
    .forEach((l, j, arr) => { labelY[l.k] = j && l.y - labelY[arr[j - 1].k] < 14 ? labelY[arr[j - 1].k] + 14 : l.y })

  const onMove = e => {
    const svg = e.currentTarget.getBoundingClientRect()
    const px = ((e.clientX - svg.left) / svg.width) * W
    const i = Math.round(((px - m.l) / iw) * (x.length - 1))
    setHover(i >= 0 && i < x.length ? i : null)
  }

  return (
    <div className="chart">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={ariaLabel} onMouseMove={onMove} onMouseLeave={() => setHover(null)}>
        {ticks.map(t => (
          <g key={t}>
            <line x1={m.l} x2={m.l + iw} y1={sy(t)} y2={sy(t)} className="grid" />
            <text x={m.l - 8} y={sy(t) + 4} className="axis" textAnchor="end">{yFormat(t)}</text>
          </g>
        ))}
        {x.map((v, i) => (i % step === 0 || i === x.length - 1) && (
          <text key={v} x={sx(i)} y={m.t + ih + 18} className="axis" textAnchor="middle">{xFormat(v)}</text>
        ))}
        {hover != null && <line x1={sx(hover)} x2={sx(hover)} y1={m.t} y2={m.t + ih} className="crosshair" />}
        {series.map(s => {
          const pts = s.values.map((v, i) => (v == null ? null : [sx(i), sy(v)])).filter(Boolean)
          const last = pts[pts.length - 1]
          return (
            <g key={s.key}>
              <polyline points={pts.map(p => p.join(',')).join(' ')} fill="none" stroke={s.color} strokeWidth="2" strokeLinejoin="round" />
              {pts.map(([px, py], i) => (
                <circle key={i} cx={px} cy={py} r={hover === i ? 5 : 3.5} fill={s.color} stroke="var(--surface)" strokeWidth="2" />
              ))}
              {last && <text x={last[0] + 10} y={labelY[s.key] + 4} className="direct">{s.label}</text>}
            </g>
          )
        })}
      </svg>
      {hover != null && (
        <div className="tooltip" style={{ left: `${(sx(hover) / W) * 100}%` }}>
          <div className="tt-title">{xFormat(x[hover])}</div>
          {series.map(s => (
            <div key={s.key} className="tt-row">
              <span className="sw" style={{ background: s.color }} />{s.label}
              <b>{s.values[hover] == null ? '–' : yFormat(s.values[hover])}</b>
            </div>
          ))}
        </div>
      )}
      <div className="legend">
        {series.map(s => <span key={s.key}><span className="sw" style={{ background: s.color }} />{s.label}</span>)}
      </div>
    </div>
  )
}
