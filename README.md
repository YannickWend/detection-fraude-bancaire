# Détection de fraude bancaire – scikit-learn contre Spark MLlib

Projet Big Data 3TEL (ENIT).
Jeu IBM Credit Card Transactions (Kaggle `ealtman2019/credit-card-transactions`), 30 % des clients
(graine 42). Comparaison HistGradientBoostingClassifier (scikit-learn) / GBTClassifier (Spark MLlib)
avec le même protocole, puis application FastAPI + React qui utilise le modèle scikit-learn.

## Démarrer l'application (une commande)

```powershell
powershell -ExecutionPolicy Bypass -File start.ps1
```

- Frontend : http://127.0.0.1:5173 (pages « Tester une transaction », « Tableau de bord », « Diagrammes » (Mermaid), « À propos »)
- API : http://127.0.0.1:8000/docs

Pré-requis : Python 3.12, Node 20, et les artefacts du pipeline (`models/sklearn_final.joblib`,
`backend/store/history.db`). Le script crée `.venv` et installe le frontend s'ils manquent.

## API

| Méthode | Route | Rôle |
|---|---|---|
| GET | `/health` | état, modèle chargé, seuil, mois de test du modèle |
| POST | `/predict` | une transaction → probabilité, décision au seuil, principales raisons |
| GET | `/transactions/sample?n=30` | transactions réelles du mois de test (fraudes et normales) |
| GET | `/metrics` | résultats scikit-learn vs Spark (PR-AUC par mois, 70/15/15, passage à l'échelle) |

Les raisons sont classées par effet sur la probabilité : chaque signal (étranger, nouveau lieu,
montant élevé…) est remis à une valeur habituelle et on mesure la baisse de probabilité.

## Reproduire le pipeline (WSL Ubuntu)

```bash
sudo apt install openjdk-17-jdk-headless python3.12-venv
python3 -m venv ~/bigdata-venv && ~/bigdata-venv/bin/pip install -r requirements.txt
# data/raw/credit_card_transactions-ibm_v2.csv (archive Kaggle décompressée)
cd src
~/bigdata-venv/bin/python prepare.py            # 30 % des clients -> data/interim
~/bigdata-venv/bin/python build_features.py     # variables pandas
~/bigdata-venv/bin/python features_spark.py     # variables Spark (fenêtres)
~/bigdata-venv/bin/python parity.py             # pandas == Spark ?
~/bigdata-venv/bin/python train_sklearn.py wf && ~/bigdata-venv/bin/python train_sklearn.py ref
~/bigdata-venv/bin/python train_spark.py wf   && ~/bigdata-venv/bin/python train_spark.py ref
~/bigdata-venv/bin/python scalability.py
~/bigdata-venv/bin/python compare.py
~/bigdata-venv/bin/python build_store.py        # magasin SQLite du backend
cd .. && ~/bigdata-venv/bin/python report/build_report.py
```

Rapport PDF (Windows) :

```powershell
& 'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe' --headless=new --no-pdf-header-footer --print-to-pdf=D:\BIGDATA\report\rapport.pdf file:///D:/BIGDATA/report/rapport.html
```

Chaque script reprend là où il s'est arrêté ; tous les résultats sont écrits dans `results/`.

## Tests

```powershell
.\.venv\Scripts\python -m pytest -q tests
```

- `tests/test_features.py` : valeurs attendues, aucune fuite du futur, étiquette non utilisée, cartes indépendantes.
- `tests/test_api.py` : `/health`, `/predict` (variables identiques à l'entraînement, historique passé seulement), `/metrics`.

## Structure

| Dossier | Contenu |
|---|---|
| `data/` | données brutes et intermédiaires (non versionné) |
| `src/` | préparation, variables, entraînements, évaluation |
| `models/` | modèle scikit-learn final, correspondance MCC, modèle Spark |
| `results/` | CSV, JSON, figures, prédictions |
| `backend/` | API FastAPI + magasin SQLite |
| `frontend/` | React + Vite |
| `report/` | rapport d'une page (source HTML + PDF) |
