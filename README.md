# Détection de fraude bancaire – scikit-learn contre Spark MLlib

Projet Big Data 3TEL (ENIT).

Ce projet détecte les fraudes à la carte bancaire et compare deux bibliothèques à protocole égal :
**scikit-learn** (`HistGradientBoostingClassifier`) et **Spark MLlib** (`GBTClassifier`). Le modèle
scikit-learn est ensuite utilisé dans une application web (FastAPI + React) qui évalue une
transaction et explique sa décision.

**Données :** [IBM Credit Card Transactions](https://www.kaggle.com/datasets/ealtman2019/credit-card-transactions)
(Kaggle), des transactions synthétiques. On garde 30 % des clients, soit 7 087 091 transactions dont
9 028 fraudes (0,13 %).

## Résultats

| | scikit-learn | Spark MLlib |
|---|---|---|
| PR-AUC, réentraînement mensuel (moyenne de 21 mois) | **0,615** | 0,565 |
| PR-AUC, modèle figé (70/15/15) | **0,235** | 0,169 |
| Précision, tous mois regroupés | 0,331 | **0,613** |
| Rappel, tous mois regroupés | **0,558** | 0,505 |
| F1, tous mois regroupés | 0,415 | **0,554** |
| Temps d'entraînement cumulé (21 mois) | **61 s** | 1 775 s |

![PR-AUC par mois de test](results/figures/pr_auc_monthly.png)

- **Il faut réentraîner le modèle :** les fraudes changent avec le temps, et un modèle figé perd
  l'essentiel de sa performance.
- **scikit-learn** classe mieux les transactions et s'entraîne environ 29 fois plus vite sur une seule machine.
- **Spark** déclenche moins de fausses alertes aux seuils choisis, d'où un meilleur F1.

Ces résultats viennent de données synthétiques et de Spark en mode local : ils ne se transposent pas
tels quels à une banque réelle ni à un cluster. Détails dans le [rapport](report/rapport.pdf) et dans
[`results/`](results/).

## Lancer l'application

### 1. Prérequis

- [Python 3.12](https://www.python.org/downloads/)
- [Node.js 20](https://nodejs.org/) (avec npm)

### 2. Fichiers à récupérer

Ces fichiers **ne sont pas dans le dépôt**, et l'application ne démarre pas sans eux :

| Fichier | Contenu | Taille |
|---|---|---|
| `models/sklearn_final.joblib` | modèle entraîné | 674 Ko |
| `backend/store/history.db` | historique des cartes (SQLite) | 972 Mo |
| `backend/store/samples.json` | transactions d'exemple | 77 Ko |

Demandez-les au propriétaire du dépôt et placez-les aux emplacements indiqués, ou recréez-les avec
le [pipeline](#reproduire-le-pipeline).

### 3. Démarrage

**macOS / Linux**

```bash
./start.sh
```

**Windows (PowerShell)**

```powershell
powershell -ExecutionPolicy Bypass -File start.ps1
```

Au premier lancement, le script crée l'environnement Python `.venv` et installe le frontend, ce qui
prend quelques minutes. `Ctrl+C` arrête le tout.

- Application : http://127.0.0.1:5173
- Documentation de l'API : http://127.0.0.1:8000/docs

La première prédiction peut prendre une trentaine de secondes, les suivantes quelques secondes.

## API

| Méthode | Route | Rôle |
|---|---|---|
| GET | `/health` | état, modèle chargé, seuil, mois de test du modèle |
| POST | `/predict` | une transaction → probabilité, décision au seuil, principales raisons |
| GET | `/transactions/sample?n=30` | transactions du mois de test (fraudes et normales) |
| GET | `/metrics` | résultats scikit-learn et Spark |

Les raisons sont classées par effet sur la probabilité : chaque signal (étranger, nouveau lieu,
montant élevé…) est remis à une valeur habituelle et on mesure la baisse de probabilité.

## Comment ça marche

1. **Préparation :** tirage de 30 % des clients, en gardant tout l'historique de chacun.
2. **Variables :** chaque transaction est comparée au passé de sa carte (montant, lieu, commerçant,
   fréquence), jamais au futur. Elles sont calculées avec pandas et avec Spark, et un contrôle vérifie
   que les deux versions concordent.
3. **Entraînement mensuel :** pour tester le mois M, on entraîne sur les mois M-26 à M-3 et on choisit
   le seuil d'alerte sur M-2. M-1 est ignoré, car les fraudes sont confirmées avec du retard.
4. **Déséquilibre :** les fraudes reçoivent un poids plus fort à l'entraînement ; le test n'est jamais rééquilibré.

## Reproduire le pipeline

Le pipeline a été exécuté sous Ubuntu 24.04 (WSL sous Windows). Il demande Python 3.12 et Java 17.

> **Mémoire :** Spark est réglé sur 48 Go dans `src/spark_session.py` (paramètre `memory`). Adaptez
> cette valeur à votre machine.

```bash
sudo apt install openjdk-17-jdk-headless python3.12-venv
python3.12 -m venv ~/bigdata-venv
source ~/bigdata-venv/bin/activate
pip install -r requirements.txt
```

Téléchargez les données sur [Kaggle](https://www.kaggle.com/datasets/ealtman2019/credit-card-transactions)
et placez le CSV ici : `data/raw/credit_card_transactions-ibm_v2.csv`. Puis :

```bash
mkdir -p data/features
cd src
python prepare.py              # échantillon de 30 % des clients
python build_features.py       # variables avec pandas
python features_spark.py       # variables avec Spark
python parity.py               # contrôle pandas = Spark
python train_sklearn.py wf     # scikit-learn, réentraînement mensuel
python train_sklearn.py ref    # scikit-learn, modèle figé (avant Spark ref)
python train_spark.py wf       # Spark, réentraînement mensuel
python train_spark.py ref      # Spark, modèle figé
python scalability.py          # temps selon le nombre de cœurs
python compare.py              # synthèse et graphique
python build_store.py          # base SQLite de l'application
cd ..
python report/build_report.py  # rapport HTML
```

> **Important :** les entraînements mensuels et `scalability.py` sautent ce qui figure déjà dans
> `results/`. Comme ces résultats sont versionnés, supprimez `results/wf_sklearn.csv`,
> `results/wf_spark.csv` et `results/scalability.csv` avant de tout recalculer. Sinon, rien n'est
> réentraîné et `models/sklearn_final.joblib` n'est pas créé.

Pour obtenir le PDF, ouvrez `report/rapport.html` dans un navigateur et imprimez-le en PDF.

## Tests

Après un premier lancement de l'application (qui crée `.venv`) :

```bash
.venv/bin/python -m pytest -q tests            # macOS / Linux
```

```powershell
.\.venv\Scripts\python -m pytest -q tests      # Windows
```

- `tests/test_features.py` : valeurs attendues, aucune fuite du futur, cartes indépendantes.
- `tests/test_api.py` : routes de l'API ; ignoré si le modèle ou la base est absent.

`test_predict_matches_offline_features` a aussi besoin de `data/features/features_pd.parquet`, produit
par le pipeline : avec l'application seule, il échoue, et c'est attendu.

## Structure

| Dossier | Contenu |
|---|---|
| `src/` | préparation, variables, entraînements, évaluation |
| `results/` | métriques, figures et prédictions |
| `report/` | rapport (HTML et PDF) et son script |
| `backend/` | API FastAPI ; base SQLite dans `store/` (non versionnée) |
| `frontend/` | interface React + Vite |
| `models/` | métadonnées du modèle et codes MCC ; modèles entraînés non versionnés |
| `tests/` | tests des variables et de l'API |
| `data/` | données brutes et intermédiaires (non versionné) |
