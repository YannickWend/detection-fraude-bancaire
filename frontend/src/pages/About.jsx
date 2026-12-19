import { useEffect, useState } from 'react'
import { api } from '../api.js'

const n = x => (x == null ? '…' : Number(x).toLocaleString('fr-FR'))

export default function About({ health }) {
  const [m, setM] = useState(null)
  useEffect(() => { api.metrics().then(setM).catch(() => {}) }, [])
  const full = m?.data?.full_dataset, s = m?.data?.sample

  return (
    <div className="stack prose">
      <section className="card">
        <h2>Jeu de données</h2>
        <p><b>IBM Credit Card Transactions</b> (Kaggle, ealtman2019) : transactions <b>synthétiques</b> générées par IBM,
          de {full?.first_ts?.slice(0, 4) ?? '…'} à {full?.last_ts?.slice(0, 7) ?? '…'}.</p>
        <table>
          <thead><tr><th></th><th className="r">Jeu complet</th><th className="r">Échantillon (30 % des clients)</th></tr></thead>
          <tbody>
            <tr><td>Transactions</td><td className="r">{n(full?.rows)}</td><td className="r">{n(s?.rows)}</td></tr>
            <tr><td>Clients / cartes</td><td className="r">{n(full?.users)} / {n(full?.cards)}</td><td className="r">{n(s?.users)} / {n(s?.cards)}</td></tr>
            <tr><td>Fraudes</td><td className="r">{n(full?.frauds)} ({full?.fraud_rate_pct?.toLocaleString("fr-FR")} %)</td><td className="r">{n(s?.frauds)} ({s?.fraud_rate_pct?.toLocaleString("fr-FR")} %)</td></tr>
            <tr><td>Dernière fraude</td><td className="r">{full?.last_fraud_ts?.slice(0, 10) ?? '…'}</td><td className="r">{s?.last_fraud_ts?.slice(0, 10) ?? '…'}</td></tr>
          </tbody>
        </table>
        <p>Les clients sont tirés au hasard (graine 42) : toutes les transactions d'un client sont gardées, jamais des lignes isolées.
          Aucune fraude n'existe après octobre 2019 : novembre 2019 → février 2020 est exclu de l'évaluation.</p>
      </section>

      <section className="card">
        <h2>Variables</h2>
        <p>Calculées par carte, dans l'ordre chronologique, <b>uniquement à partir du passé</b> : heure, jour de la semaine, nuit,
          montant (et son logarithme), remboursement, erreurs (PIN, solde, CVV…), secondes depuis la transaction précédente,
          montant rapporté à la moyenne passée de la carte, rang dans la journée, nouveau commerçant, nouveau lieu,
          en ligne, à l'étranger, part des transactions passées dans ce lieu et à l'étranger, nombre de transactions
          dans la dernière heure et les dernières 24 h, code MCC (catégorie).</p>
        <p>Les mêmes variables sont calculées avec pandas (scikit-learn, application) et avec les fonctions de fenêtre
          de Spark ; un contrôle vérifie que les deux sont identiques ligne à ligne.</p>
      </section>

      <section className="card">
        <h2>Protocole</h2>
        <ul>
          <li><b>Réentraînement mensuel</b> (protocole principal) : pour chaque mois M de février 2018 à octobre 2019,
            entraînement sur les 24 mois M−26…M−3, seuil = F1 maximal sur M−2, mois M−1 ignoré (délai de connaissance
            des fraudes), test sur M.</li>
          <li><b>Référence</b> : découpage temporel 70 / 15 / 15 ; la validation sert à l'arrêt anticipé et au seuil.</li>
          <li>Déséquilibre : poids des fraudes = nombre de normales / nombre de fraudes ; le test n'est jamais rééquilibré.</li>
          <li>Mêmes réglages des deux côtés : profondeur 6, taux d'apprentissage 0,1, 100 arbres, 20 exemples minimum par feuille.
            Seule la bibliothèque change : <b>HistGradientBoostingClassifier</b> (scikit-learn) contre <b>GBTClassifier</b> (Spark MLlib).</li>
          <li>Métriques : PR-AUC (principale), ROC-AUC, précision, rappel, F1, nombre d'alertes, temps d'entraînement.</li>
        </ul>
      </section>

      <section className="card">
        <h2>Limites</h2>
        <ul>
          <li><b>Dérive des fraudes</b> : jusqu'en 2016 les fraudes sont surtout en ligne ; à partir de fin 2017 elles passent
            par la puce, à l'étranger (surtout l'Italie). Un modèle figé s'effondre ; il faut réentraîner chaque mois.</li>
          <li><b>Données synthétiques</b> : les schémas de fraude sont produits par un simulateur ; les scores ne se
            transposent pas tels quels à des données bancaires réelles.</li>
          <li>Peu de fraudes par mois de test (quelques dizaines) : les scores mensuels sont bruités.</li>
          <li>Les deux algorithmes ne sont pas strictement identiques (histogrammes et pas de Newton côté scikit-learn,
            gradient du premier ordre côté Spark) malgré des réglages alignés.</li>
          <li>Spark tourne ici sur une seule machine (mode local) ; le passage à l'échelle mesure le nombre de cœurs.</li>
        </ul>
      </section>

      <section className="card">
        <h2>Application</h2>
        <p>Backend FastAPI : modèle scikit-learn final {health ? `(mois de test ${health.model_month}, seuil ${(100 * health.threshold).toFixed(2)} %)` : ''},
          historique des transactions dans SQLite pour recalculer les variables comportementales de la carte.
          Frontend React + Vite.</p>
      </section>
    </div>
  )
}
