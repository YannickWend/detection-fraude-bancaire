# Projet Big Data 3TEL (ENIT) - détection de fraude carte bancaire

Créé par Mohamed Chihaoui.

## Objet
Comparer scikit-learn (HistGradientBoostingClassifier) et Spark MLlib (GBTClassifier) sur le jeu
IBM Credit Card Transactions (Kaggle ealtman2019), puis servir le modèle scikit-learn dans une
application FastAPI + React. Livrables en français.

## Environnement
- Pipeline (préparation, variables, entraînements) : **WSL Ubuntu 24.04**, venv `~/bigdata-venv`
  (pyspark 4.0.1, scikit-learn 1.6.1, pandas 2.2.3, pyarrow 18.1.0, numpy 2.1.3), JDK 17.
  Lancer depuis `src/` : `~/bigdata-venv/bin/python <script>.py`.
- Application : Windows (backend FastAPI + frontend React/Vite).

## Décisions figées (ne pas changer sans accord)
- 30 % des clients, SEED = 42, échantillonnage **par client** ; toutes les années.
- Aucune fraude après le 2019-10-27 : évaluation limitée à <= 2019-10.
- Variables par carte, ordre (ts, row_id), **passé strict uniquement** ; sentinelle -1 si pas d'historique.
  Exclues : merchant_state brut, use_chip brut, nombre total de transactions passées.
- Réentraînement mensuel : mois M de 2018-02 à 2019-10 ; entraînement M-26..M-3 (24 mois),
  seuil = F1 max sur M-2 (hors entraînement), M-1 ignoré (délai d'étiquette), test M.
- Référence : 70/15/15 temporel ; validation = arrêt anticipé (règle Spark validationTol 0.01) + seuil.
- Poids fraude = normales / fraudes (train). Test jamais rééquilibré.
- Mêmes réglages des deux côtés : profondeur 6, lr 0.1, 100 arbres, min 20 par feuille, 255 bins.

## Pipeline
1. `prepare.py` -> `data/interim/transactions.parquet`, `results/data_summary.json`
2. `build_features.py` (pandas) et `features_spark.py` (fenêtres Spark) -> `data/features/`
3. `parity.py` -> `results/feature_parity.json` (les deux implémentations sont identiques)
4. `train_sklearn.py wf|ref`, `train_spark.py wf|ref` -> `results/wf_*.csv`, `results/ref_*.json`
5. `scalability.py` -> `results/scalability.csv` ; `compare.py` -> `results/comparison*.{json,csv}`
Tous les scripts reprennent là où ils se sont arrêtés (résultats écrits au fil de l'eau).

## Règles
- Aucun chiffre inventé : tout chiffre du rapport vient d'un fichier de `results/`.
- `data/` n'est pas versionné.
- Tests : `python -m pytest -q tests/`.
