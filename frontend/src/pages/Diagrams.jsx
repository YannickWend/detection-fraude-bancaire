import Mermaid from '../components/Mermaid.jsx'

// Les dates du protocole mensuel viennent de /health (modèle final) : rien n'est écrit à la main.
function walkForward(h) {
  if (!h?.train_window?.[0]) return null
  const end = ym => { const [y, m] = ym.split('-').map(Number); return new Date(Date.UTC(y, m, 0)).toISOString().slice(0, 10) }
  const start = ym => `${ym}-01`
  const prev = ym => { const [y, m] = ym.split('-').map(Number); const d = new Date(Date.UTC(y, m - 2, 1)); return d.toISOString().slice(0, 7) }
  const skip = prev(h.model_month)
  return `gantt
    title Modèle final : test sur ${h.model_month}
    dateFormat YYYY-MM-DD
    axisFormat %m/%Y
    section Entraînement
    24 mois (M−26 … M−3) :done, tr, ${start(h.train_window[0])}, ${end(h.train_window[1])}
    section Seuil
    F1 maximal sur M−2 :active, th, ${start(h.threshold_month)}, ${end(h.threshold_month)}
    section Délai
    M−1 ignoré (fraudes pas encore connues) :crit, sk, ${start(skip)}, ${end(skip)}
    section Test
    Mois M :te, ${start(h.model_month)}, ${end(h.model_month)}`
}

const PIPELINE = `flowchart LR
  A[("CSV Kaggle<br/>24,4 M transactions")] --> B["prepare.py<br/>30 % des clients<br/>graine 42"]
  B --> C[("Parquet<br/>data/interim")]
  C --> D["Variables pandas<br/>features.py"]
  C --> E["Variables Spark<br/>fenêtres"]
  D --> P{"parity.py<br/>identiques ?"}
  E --> P
  D --> F["scikit-learn<br/>HistGradientBoosting"]
  E --> G["Spark MLlib<br/>GBTClassifier"]
  F --> R[("results/<br/>CSV, JSON")]
  G --> R
  F --> M[["Modèle final<br/>joblib"]]
  R --> W["Rapport PDF<br/>+ tableau de bord"]
  M --> API["API FastAPI"]
  classDef skl fill:#e5f0fc,stroke:#257de0,color:#161616
  classDef spk fill:#fdeee5,stroke:#f47230,color:#161616
  class D,F skl
  class E,G spk`

const PROTOCOL = `flowchart TB
  S["Même échantillon, mêmes variables,<br/>mêmes réglages : profondeur 6, taux 0,1,<br/>100 arbres, poids des fraudes"] --> WF & REF
  subgraph WF["Mensuel (principal)"]
    direction TB
    W1["Pour chaque mois M<br/>02/2018 → 10/2019"] --> W2["Entraîner sur M−26 … M−3"]
    W2 --> W3["Seuil = F1 max sur M−2"] --> W4["Tester sur M"]
  end
  subgraph REF["Référence 70/15/15"]
    direction TB
    R1["70 % : entraînement"] --> R2["15 % : arrêt anticipé + seuil"] --> R3["15 % : test"]
  end
  WF --> MET["PR-AUC, ROC-AUC, précision,<br/>rappel, F1, alertes, temps"]
  REF --> MET`

const APP = `flowchart LR
  U(["Navigateur"]) --> FE["Frontend React + Vite<br/>:5173"]
  FE -- "/api (proxy)" --> BE["Backend FastAPI<br/>:8000"]
  BE --> MD[["Modèle scikit-learn<br/>joblib + seuil"]]
  BE --> DB[("SQLite<br/>historique des cartes")]
  BE --> RS[("results/<br/>métriques")]
  subgraph Routes
    direction TB
    H["GET /health"]
    PR["POST /predict"]
    SM["GET /transactions/sample"]
    MT["GET /metrics"]
  end
  BE -.-> Routes`

const PREDICT = `sequenceDiagram
  autonumber
  actor U as Utilisateur
  participant F as Frontend
  participant A as API FastAPI
  participant D as SQLite
  participant M as Modèle
  U->>F: Saisit ou choisit une transaction
  F->>A: POST /predict
  A->>D: Historique de la carte (passé strict)
  D-->>A: Transactions antérieures
  A->>A: Calcul des variables (features.py)
  A->>M: predict_proba
  M-->>A: Probabilité
  A->>M: Contre-factuels (signal remis à la normale)
  M-->>A: Baisse de probabilité par signal
  A-->>F: Probabilité, décision au seuil, raisons
  F-->>U: Alerte fraude ou transaction acceptée`

const DRIFT = `timeline
  title Dérive des fraudes (échantillon)
  Jusqu'en 2016 : Fraudes surtout en ligne
  Janv.–oct. 2017 : Aucune fraude
  Nov. 2017 : Nouveau schéma (puce, à l'étranger)
  2018–2019 : Puce et étranger, Italie en tête : Le modèle figé s'effondre`

export default function Diagrams({ health }) {
  const wf = walkForward(health)
  const items = [
    { title: 'Chaîne de traitement', text: 'Des données brutes au modèle servi par l\'API. Bleu : scikit-learn, orange : Spark.', code: PIPELINE },
    { title: 'Protocole d\'évaluation', text: 'Les deux bibliothèques suivent exactement le même protocole.', code: PROTOCOL },
    ...(wf ? [{ title: 'Fenêtres du réentraînement mensuel', text: 'Exemple du modèle final utilisé par l\'application.', code: wf }] : []),
    { title: 'Architecture de l\'application', text: 'Le frontend appelle le backend via le proxy Vite.', code: APP },
    { title: 'Évaluation d\'une transaction', text: 'Ce qui se passe quand on clique sur « Évaluer le risque ».', code: PREDICT },
    { title: 'Dérive des fraudes', text: 'Pourquoi il faut réentraîner chaque mois.', code: DRIFT },
  ]
  return (
    <div className="stack">
      {items.map(it => (
        <section key={it.title} className="card">
          <h2>{it.title}</h2>
          <p className="muted small">{it.text}</p>
          <Mermaid code={it.code} title={it.title} />
        </section>
      ))}
    </div>
  )
}
