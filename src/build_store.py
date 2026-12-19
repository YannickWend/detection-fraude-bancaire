"""Construit le magasin d'historique du backend.

- backend/store/history.db (SQLite) : toutes les transactions de l'echantillon, index (user, card, ts)
- backend/store/samples.json : transactions reelles du mois de test du modele final (fraudes + normales)
Usage : python src/build_store.py
"""
import json
import sqlite3

import numpy as np
import pandas as pd

from common import ROOT, SEED

STORE = ROOT / "backend/store"
STORE.mkdir(parents=True, exist_ok=True)
COLS = ["row_id", "user", "card", "ts", "amount", "use_chip", "merchant_name", "merchant_city",
        "merchant_state", "zip", "mcc", "errors", "is_fraud"]

df = pd.read_parquet(ROOT / "data/interim/transactions.parquet", columns=COLS)
df["ts"] = df.ts.dt.strftime("%Y-%m-%dT%H:%M:%S")
db = STORE / "history.db"
db.unlink(missing_ok=True)
con = sqlite3.connect(db)
df.to_sql("tx", con, index=False, chunksize=200_000)
con.execute("CREATE INDEX ix_card ON tx(user, card, ts, row_id)")
con.execute("CREATE UNIQUE INDEX ix_row ON tx(row_id)")
con.commit()
con.close()

meta = json.loads((ROOT / "models/sklearn_final.json").read_text())
month = meta["test"]
m = df[df.ts.str.startswith(month)]
rng = np.random.default_rng(SEED)
fr = m[m.is_fraud == 1]
no = m[m.is_fraud == 0].iloc[rng.choice((m.is_fraud == 0).sum(), size=200, replace=False)]
samples = pd.concat([fr, no]).sort_values("ts")
samples = samples.astype(object).where(samples.notna(), None)
(STORE / "samples.json").write_text(json.dumps(samples.to_dict(orient="records"), default=int))
print(f"{len(df):,} lignes dans history.db ; {len(fr)} fraudes + {len(no)} normales ({month}) dans samples.json")
