// Appels au backend FastAPI (proxy Vite : /api -> 127.0.0.1:8000)
const BASE = import.meta.env.VITE_API_URL || '/api'

async function req(path, opts = {}) {
  const r = await fetch(BASE + path, { headers: { 'Content-Type': 'application/json' }, ...opts })
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`
    try { const j = await r.json(); msg = j.detail ? (typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail)) : msg } catch { /* vide */ }
    throw new Error(msg)
  }
  return r.json()
}

export const api = {
  health: () => req('/health'),
  samples: (n = 30) => req(`/transactions/sample?n=${n}`),
  metrics: () => req('/metrics'),
  predict: tx => req('/predict', { method: 'POST', body: JSON.stringify(tx) }),
}

export const pct = (x, d = 1) => (x == null ? '–' : `${(100 * x).toFixed(d)} %`)
export const num = (x, d = 3) => (x == null ? '–' : Number(x).toFixed(d))
export const money = x => (x == null ? '–' : `${Number(x).toLocaleString('fr-FR', { minimumFractionDigits: 2, maximumFractionDigits: 2 })} $`)
