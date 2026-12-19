import { useEffect, useState } from 'react'
import { api } from './api.js'
import TestPage from './pages/TestPage.jsx'
import Dashboard from './pages/Dashboard.jsx'
import About from './pages/About.jsx'
import Diagrams from './pages/Diagrams.jsx'

const PAGES = [
  { id: 'test', label: 'Tester une transaction' },
  { id: 'dashboard', label: 'Tableau de bord' },
  { id: 'diagrams', label: 'Diagrammes' },
  { id: 'about', label: 'À propos' },
]

export default function App() {
  const [page, setPage] = useState(() => location.hash.slice(1) || 'test')
  const [health, setHealth] = useState(null)
  const [healthErr, setHealthErr] = useState(null)

  useEffect(() => {
    const onHash = () => setPage(location.hash.slice(1) || 'test')
    window.addEventListener('hashchange', onHash)
    api.health().then(setHealth).catch(e => setHealthErr(e.message))
    return () => window.removeEventListener('hashchange', onHash)
  }, [])

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className="brand-strong">Fraude bancaire</span>
          <span className="brand-light">scikit-learn vs Spark MLlib</span>
        </div>
        <nav>
          {PAGES.map(p => (
            <a key={p.id} href={`#${p.id}`} className={page === p.id ? 'active' : ''}>{p.label}</a>
          ))}
        </nav>
        <div className={`status ${health ? 'ok' : healthErr ? 'ko' : ''}`} title={healthErr || ''}>
          <span className="dot" aria-hidden="true" />
          {health ? 'API connectée' : healthErr ? 'API injoignable' : 'Connexion…'}
        </div>
      </header>
      <main>
        {page === 'test' && <TestPage health={health} />}
        {page === 'dashboard' && <Dashboard />}
        {page === 'diagrams' && <Diagrams health={health} />}
        {page === 'about' && <About health={health} />}
      </main>
      <footer>Projet Big Data 3TEL – ENIT</footer>
    </div>
  )
}
