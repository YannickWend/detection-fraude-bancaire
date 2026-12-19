import { useEffect, useState } from 'react'
import { api, money, pct } from '../api.js'

const EMPTY = {
  user: '', card: '0', date: '2019-10-15', time: '12:00', amount: '',
  merchant_name: '', merchant_city: '', merchant_state: '', zip: '', mcc: '5411',
  use_chip: 'Chip Transaction', errors: '', row_id: null,
}
const CHIP = { 'Chip Transaction': 'Puce', 'Swipe Transaction': 'Piste magnétique', 'Online Transaction': 'En ligne' }

function fromSample(s) {
  return {
    user: String(s.user), card: String(s.card), date: s.ts.slice(0, 10), time: s.ts.slice(11, 16),
    amount: String(s.amount), merchant_name: String(s.merchant_name), merchant_city: s.merchant_city || '',
    merchant_state: s.merchant_state || '', zip: s.zip == null ? '' : String(Math.round(s.zip)),
    mcc: String(s.mcc), use_chip: s.use_chip, errors: s.errors || '', row_id: s.row_id,
  }
}

export default function TestPage({ health }) {
  const [samples, setSamples] = useState([])
  const [filter, setFilter] = useState('all')
  const [form, setForm] = useState(EMPTY)
  const [selected, setSelected] = useState(null)
  const [result, setResult] = useState(null)
  const [err, setErr] = useState(null)
  const [busy, setBusy] = useState(false)

  useEffect(() => { api.samples(40).then(setSamples).catch(e => setErr(e.message)) }, [])

  const pick = s => { setSelected(s); setForm(fromSample(s)); setResult(null); setErr(null) }
  const set = k => e => { setForm(f => ({ ...f, [k]: e.target.value, row_id: null })); setSelected(null) }

  async function submit(e) {
    e.preventDefault()
    setBusy(true); setErr(null); setResult(null)
    try {
      const body = {
        user: Number(form.user), card: Number(form.card), ts: `${form.date}T${form.time}:00`,
        amount: Number(form.amount), merchant_name: (form.merchant_name || '0').trim(),  // texte : entier 64 bits
        merchant_city: form.merchant_city || null, merchant_state: form.merchant_state.trim() || null,
        zip: form.zip ? Number(form.zip) : null, mcc: Number(form.mcc), use_chip: form.use_chip,
        errors: form.errors.trim() || null, row_id: form.row_id,
      }
      setResult(await api.predict(body))
    } catch (e2) { setErr(e2.message) } finally { setBusy(false) }
  }

  const shown = samples.filter(s => filter === 'all' || (filter === 'fraud' ? s.is_fraud : !s.is_fraud))

  return (
    <div className="grid-2">
      <section className="card">
        <h2>Transactions réelles de test</h2>
        <p className="muted">Transactions de la période de test du modèle final ({health?.model_month || '…'}), jamais vues à l'entraînement.</p>
        <div className="seg" role="tablist">
          {[['all', 'Toutes'], ['fraud', 'Fraudes'], ['normal', 'Normales']].map(([k, l]) => (
            <button key={k} className={filter === k ? 'on' : ''} onClick={() => setFilter(k)}>{l}</button>
          ))}
        </div>
        <div className="sample-list">
          <table>
            <thead><tr><th>Date</th><th>Carte</th><th className="r">Montant</th><th>Lieu</th><th>Réel</th></tr></thead>
            <tbody>
              {shown.map(s => (
                <tr key={s.row_id} className={selected?.row_id === s.row_id ? 'sel' : ''} onClick={() => pick(s)}>
                  <td>{s.ts.slice(0, 16).replace('T', ' ')}</td>
                  <td>{s.user}-{s.card}</td>
                  <td className="r">{money(s.amount)}</td>
                  <td>{s.merchant_state || 'En ligne'}</td>
                  <td>{s.is_fraud ? <span className="tag bad">Fraude</span> : <span className="tag">Normale</span>}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="card">
        <h2>Transaction à évaluer</h2>
        <form onSubmit={submit} className="form">
          <label>Client<input required type="number" min="0" value={form.user} onChange={set('user')} /></label>
          <label>Carte<input required type="number" min="0" value={form.card} onChange={set('card')} /></label>
          <label>Date<input required type="date" value={form.date} onChange={set('date')} /></label>
          <label>Heure<input required type="time" value={form.time} onChange={set('time')} /></label>
          <label>Montant ($)<input required type="number" step="0.01" value={form.amount} onChange={set('amount')} /></label>
          <label>Type de paiement
            <select value={form.use_chip} onChange={set('use_chip')}>
              {Object.entries(CHIP).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
            </select>
          </label>
          <label>Commerçant (identifiant)<input inputMode="numeric" pattern="-?[0-9]+" value={form.merchant_name} onChange={set('merchant_name')} /></label>
          <label>Code MCC<input required type="number" value={form.mcc} onChange={set('mcc')} /></label>
          <label>Ville<input value={form.merchant_city} onChange={set('merchant_city')} placeholder="ONLINE si en ligne" /></label>
          <label>État / pays<input value={form.merchant_state} onChange={set('merchant_state')} placeholder="CA, NY, Italy… (vide = en ligne)" /></label>
          <label>Code postal<input value={form.zip} onChange={set('zip')} /></label>
          <label>Erreurs<input value={form.errors} onChange={set('errors')} placeholder="Bad PIN, Technical Glitch…" /></label>
          <button className="primary" disabled={busy}>{busy ? 'Calcul…' : 'Évaluer le risque'}</button>
        </form>
        {err && <div className="alert">{err}</div>}
        {result && <Result r={result} />}
      </section>
    </div>
  )
}

function Result({ r }) {
  const fraud = r.decision === 'fraude'
  return (
    <div className={`result ${fraud ? 'bad' : 'good'}`}>
      <div className="result-head">
        <div>
          <div className="label">Probabilité de fraude</div>
          <div className="hero">{pct(r.probability, 2)}</div>
        </div>
        <div className={`decision ${fraud ? 'bad' : 'good'}`}>
          <span aria-hidden="true">{fraud ? '⚠' : '✓'}</span> {fraud ? 'Alerte fraude' : 'Transaction acceptée'}
        </div>
      </div>
      <div className="meter" aria-hidden="true">
        <div className="fill" style={{ width: `${Math.min(100, 100 * r.probability)}%` }} />
        <div className="thr" style={{ left: `${Math.min(100, 100 * r.threshold)}%` }} title="Seuil" />
      </div>
      <p className="muted small">Seuil de décision : {pct(r.threshold, 2)} (F1 maximal sur le mois {r.threshold_month}) · historique de la carte : {r.history_size.toLocaleString('fr-FR')} transactions</p>
      {r.actual != null && (
        <p className="small">Étiquette réelle : <b>{r.actual ? 'fraude' : 'normale'}</b> — {r.actual === (fraud ? 1 : 0) ? 'le modèle a raison' : 'le modèle se trompe'}</p>
      )}
      <h3>Principales raisons</h3>
      {r.reasons.length ? (
        <ul className="reasons">{r.reasons.map((x, i) => <li key={i}>{x}</li>)}</ul>
      ) : <p className="muted small">Aucun signal inhabituel par rapport à l'historique de la carte.</p>}
    </div>
  )
}
