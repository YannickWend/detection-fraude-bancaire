import { useEffect, useId, useRef, useState } from 'react'

// Mermaid est chargé à la demande (bundle séparé, aucun CDN)
let mermaidPromise = null
function getMermaid() {
  if (!mermaidPromise) {
    mermaidPromise = import('mermaid').then(({ default: m }) => {
      m.initialize({
        startOnLoad: false,
        securityLevel: 'strict',
        theme: 'base',
        fontFamily: "'IBM Plex Sans', 'Segoe UI', system-ui, sans-serif",
        themeVariables: {
          primaryColor: '#edf5ff', primaryBorderColor: '#0f62fe', primaryTextColor: '#161616',
          secondaryColor: '#fff2e8', tertiaryColor: '#f4f4f4', lineColor: '#525252', fontSize: '14px',
        },
        gantt: { barHeight: 26, fontSize: 13, sectionFontSize: 13 },
      })
      return m
    })
  }
  return mermaidPromise
}

export default function Mermaid({ code, title }) {
  const ref = useRef(null)
  const id = 'mmd' + useId().replace(/[^a-zA-Z0-9]/g, '')
  const [err, setErr] = useState(null)
  const [showCode, setShowCode] = useState(false)

  useEffect(() => {
    let alive = true
    getMermaid()
      .then(m => m.render(id, code))
      .then(({ svg }) => { if (alive && ref.current) { ref.current.innerHTML = svg; setErr(null) } })
      .catch(e => alive && setErr(String(e?.message || e)))
    return () => { alive = false }
  }, [code, id])

  return (
    <div className="mermaid-box">
      <div className="mermaid-tools">
        <button className="link" onClick={() => setShowCode(s => !s)}>{showCode ? 'Masquer le code' : 'Voir le code Mermaid'}</button>
        <button className="link" onClick={() => navigator.clipboard?.writeText(code)}>Copier</button>
      </div>
      {err && <div className="alert">Diagramme invalide : {err}</div>}
      <div ref={ref} className="mermaid-svg" role="img" aria-label={title} />
      {showCode && <pre className="code">{code}</pre>}
    </div>
  )
}
