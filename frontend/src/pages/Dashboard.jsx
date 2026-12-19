import { useEffect, useState } from 'react'
import { api, num, pct } from '../api.js'
import LineChart from '../components/LineChart.jsx'

const LIBS = [
  { key: 'sklearn', label: 'scikit-learn', color: 'var(--series-1)' },
  { key: 'spark', label: 'Spark MLlib', color: 'var(--series-2)' },
]
const MOIS = ['janv.', 'févr.', 'mars', 'avr.', 'mai', 'juin', 'juil.', 'août', 'sept.', 'oct.', 'nov.', 'déc.']
const fmtMonth = ym => `${MOIS[Number(ym.slice(5, 7)) - 1]} ${ym.slice(2, 4)}`
const sec = s => (s == null ? '–' : s >= 60 ? `${(s / 60).toFixed(1)} min` : `${s.toFixed(1)} s`)

export default function Dashboard() {
  const [m, setM] = useState(null)
  const [err, setErr] = useState(null)
  const [view, setView] = useState('chart')
  useEffect(() => { api.metrics().then(setM).catch(e => setErr(e.message)) }, [])

  if (err) return <div className="alert">Impossible de charger les métriques : {err}</div>
  if (!m) return <p className="muted">Chargement…</p>

  const months = (m.wf.sklearn.length ? m.wf.sklearn : m.wf.spark).map(r => r.month)
  const byMonth = lib => Object.fromEntries((m.wf[lib] || []).map(r => [r.month, r]))
  const idx = { sklearn: byMonth('sklearn'), spark: byMonth('spark') }
  const series = (field) => LIBS.filter(l => m.wf[l.key]?.length).map(l => ({ ...l, values: months.map(mo => idx[l.key][mo]?.[field] ?? null) }))
  const mean = (lib, f) => { const a = m.wf[lib] || []; return a.length ? a.reduce((s, r) => s + r[f], 0) / a.length : null }
  const total = (lib, f) => (m.wf[lib] || []).reduce((s, r) => s + r[f], 0)
  const scal = m.scalability || []
  const cores = [...new Set(scal.map(r => r.cores))].sort((a, b) => a - b)

  return (
    <div className="stack">
      <div className="tiles">
        {LIBS.map(l => (
          <div key={l.key} className="tile">
            <div className="tile-head"><span className="sw" style={{ background: l.color }} />{l.label} · réentraînement mensuel</div>
            <div className="tile-row">
              <div><div className="label">PR-AUC moyenne</div><div className="big">{num(mean(l.key, 'pr_auc'))}</div></div>
              <div><div className="label">F1 moyen</div><div className="big">{num(mean(l.key, 'f1'))}</div></div>
              <div><div className="label">Entraînement (21 mois)</div><div className="big">{sec(total(l.key, 'train_s'))}</div></div>
            </div>
          </div>
        ))}
      </div>

      <section className="card">
        <div className="card-head">
          <h2>PR-AUC par mois (réentraînement mensuel)</h2>
          <div className="seg">
            <button className={view === 'chart' ? 'on' : ''} onClick={() => setView('chart')}>Graphique</button>
            <button className={view === 'table' ? 'on' : ''} onClick={() => setView('table')}>Tableau</button>
          </div>
        </div>
        <p className="muted small">Chaque mois M : entraînement sur M−26…M−3, seuil choisi sur M−2, test sur M. Fraudes du mois entre parenthèses dans le tableau.</p>
        {view === 'chart' ? (
          <LineChart x={months} series={series('pr_auc')} xFormat={fmtMonth} ariaLabel="PR-AUC par mois, scikit-learn et Spark" />
        ) : (
          <div className="scroll"><table>
            <thead><tr><th>Mois</th><th className="r">Fraudes</th><th className="r">PR-AUC sklearn</th><th className="r">PR-AUC Spark</th><th className="r">F1 sklearn</th><th className="r">F1 Spark</th><th className="r">Alertes sklearn</th><th className="r">Alertes Spark</th></tr></thead>
            <tbody>{months.map(mo => (
              <tr key={mo}><td>{fmtMonth(mo)}</td><td className="r">{idx.sklearn[mo]?.frauds ?? idx.spark[mo]?.frauds}</td>
                <td className="r">{num(idx.sklearn[mo]?.pr_auc)}</td><td className="r">{num(idx.spark[mo]?.pr_auc)}</td>
                <td className="r">{num(idx.sklearn[mo]?.f1)}</td><td className="r">{num(idx.spark[mo]?.f1)}</td>
                <td className="r">{idx.sklearn[mo]?.alerts ?? '–'}</td><td className="r">{idx.spark[mo]?.alerts ?? '–'}</td></tr>
            ))}</tbody>
          </table></div>
        )}
      </section>

      <section className="card">
        <h2>Comparaison des deux protocoles (période de test)</h2>
        <div className="scroll"><table>
          <thead><tr><th>Bibliothèque</th><th>Protocole</th><th className="r">PR-AUC</th><th className="r">ROC-AUC</th><th className="r">Précision</th><th className="r">Rappel</th><th className="r">F1</th><th className="r">Alertes</th><th className="r">Entraînement</th></tr></thead>
          <tbody>
            {LIBS.map(l => [
              m.wf[l.key]?.length ? (
                <tr key={l.key + 'wf'}><td><span className="sw" style={{ background: l.color }} />{l.label}</td><td>Mensuel (moyenne 21 mois)</td>
                  <td className="r">{num(mean(l.key, 'pr_auc'))}</td><td className="r">{num(mean(l.key, 'roc_auc'))}</td>
                  <td className="r">{pct(mean(l.key, 'precision'))}</td><td className="r">{pct(mean(l.key, 'recall'))}</td>
                  <td className="r">{num(mean(l.key, 'f1'))}</td><td className="r">{total(l.key, 'alerts')}</td><td className="r">{sec(total(l.key, 'train_s'))}</td></tr>
              ) : null,
              m.ref[l.key] ? (
                <tr key={l.key + 'ref'}><td><span className="sw" style={{ background: l.color }} />{l.label}</td><td>70/15/15 figé ({m.ref[l.key].n_trees} arbres)</td>
                  <td className="r">{num(m.ref[l.key].test.pr_auc)}</td><td className="r">{num(m.ref[l.key].test.roc_auc)}</td>
                  <td className="r">{pct(m.ref[l.key].test.precision)}</td><td className="r">{pct(m.ref[l.key].test.recall)}</td>
                  <td className="r">{num(m.ref[l.key].test.f1)}</td><td className="r">{m.ref[l.key].test.alerts}</td><td className="r">{sec(m.ref[l.key].train_s)}</td></tr>
              ) : null,
            ])}
          </tbody>
        </table></div>
        <p className="muted small">Le modèle figé (70/15/15) s'effondre sur 2018–2019 : les fraudes passent du paiement en ligne (avant 2017) à la puce à l'étranger (à partir de fin 2017).</p>
      </section>

      <section className="card">
        <h2>Temps d'entraînement par mois</h2>
        <LineChart x={months} series={series('train_s')} yMax={Math.max(10, ...months.flatMap(mo => LIBS.map(l => idx[l.key][mo]?.train_s || 0))) * 1.1}
          yFormat={v => `${v.toFixed(0)} s`} xFormat={fmtMonth} height={220} ariaLabel="Temps d'entraînement par mois" />
      </section>

      {scal.length > 0 && (
        <section className="card">
          <h2>Passage à l'échelle (nombre de cœurs)</h2>
          <p className="muted small">Même charge pour chaque mesure : fenêtre d'entraînement d'octobre 2019, 100 arbres.</p>
          <LineChart x={cores.map(String)} xFormat={c => `${c} cœur${c > 1 ? 's' : ''}`}
            series={LIBS.map(l => ({ ...l, values: cores.map(c => scal.find(r => r.lib === l.key && r.cores === c)?.speedup ?? null) }))}
            yMax={Math.max(2, ...scal.map(r => r.speedup || 0)) * 1.15} yFormat={v => `×${v.toFixed(1)}`} height={220}
            ariaLabel="Accélération selon le nombre de cœurs" />
          <div className="scroll"><table>
            <thead><tr><th>Cœurs</th>{LIBS.map(l => <th key={l.key} className="r">{l.label} (temps / accélération)</th>)}</tr></thead>
            <tbody>{cores.map(c => (
              <tr key={c}><td>{c}</td>{LIBS.map(l => { const r = scal.find(x => x.lib === l.key && x.cores === c); return <td key={l.key} className="r">{r ? `${sec(r.train_s)} / ×${r.speedup?.toFixed(2)}` : '–'}</td> })}</tr>
            ))}</tbody>
          </table></div>
        </section>
      )}
    </div>
  )
}
