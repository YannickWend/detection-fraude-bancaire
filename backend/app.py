"""API FastAPI : detection de fraude avec le modele scikit-learn.

Lancer : uvicorn backend.app:app --host 127.0.0.1 --port 8000   (depuis la racine du projet)
"""
from __future__ import annotations

import json
import sqlite3
import sys
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features import FEATURES, compute_features  # noqa: E402

STORE = Path(__file__).resolve().parent / "store"
RES = ROOT / "results"
MODEL_PATH = ROOT / "models/sklearn_final.joblib"

app = FastAPI(title="Détection de fraude – API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
                   allow_methods=["*"], allow_headers=["*"])


class Transaction(BaseModel):
    user: int = Field(ge=0)
    card: int = Field(ge=0)
    ts: datetime
    amount: float
    merchant_name: int = 0
    merchant_city: str | None = None
    merchant_state: str | None = None        # vide / null = en ligne
    zip: float | None = None
    mcc: int
    use_chip: str | None = None
    errors: str | None = None
    row_id: int | None = None                # transaction reelle : exclut elle-meme et la suite


@lru_cache
def model():
    return joblib.load(MODEL_PATH)


@lru_cache
def meta() -> dict:
    return json.loads((ROOT / "models/sklearn_final.json").read_text())


@lru_cache
def mcc_map() -> dict[int, int]:
    return {int(k): v for k, v in json.loads((ROOT / "models/mcc_map.json").read_text()).items()}


def db() -> sqlite3.Connection:
    return sqlite3.connect(STORE / "history.db")


def history(tx: Transaction) -> pd.DataFrame:
    """Transactions de la carte STRICTEMENT anterieures a tx."""
    ts = tx.ts.strftime("%Y-%m-%dT%H:%M:%S")
    q = "SELECT row_id, user, card, ts, amount, merchant_name, merchant_state, mcc, errors FROM tx WHERE user=? AND card=? AND "
    if tx.row_id is not None:
        q += "(ts < ? OR (ts = ? AND row_id < ?))"
        args = (tx.user, tx.card, ts, ts, tx.row_id)
    else:
        q += "ts < ?"   # saisie libre : passe strict (n'inclut pas une transaction reelle de la meme minute)
        args = (tx.user, tx.card, ts)
    with db() as con:
        h = pd.read_sql_query(q, con, params=args)
    h["ts"] = pd.to_datetime(h.ts)
    return h


def featurize(tx: Transaction) -> tuple[pd.DataFrame, int]:
    h = history(tx)
    if h.empty:
        raise HTTPException(404, f"Carte {tx.user}-{tx.card} inconnue (aucun historique avant cette date).")
    state = (tx.merchant_state or "").strip() or None
    new = pd.DataFrame([{"row_id": np.iinfo(np.int64).max, "user": tx.user, "card": tx.card,
                         "ts": pd.Timestamp(tx.ts.replace(tzinfo=None)).floor("min"), "amount": tx.amount,
                         "merchant_name": tx.merchant_name, "merchant_state": state, "mcc": tx.mcc,
                         "errors": (tx.errors or "").strip() or None}])
    f = compute_features(pd.concat([h, new], ignore_index=True), mcc_map())
    return f.iloc[[-1]][FEATURES].reset_index(drop=True), len(h)


def proba(X: pd.DataFrame) -> np.ndarray:
    return model().predict_proba(X[FEATURES])[:, 1]


def reasons(x: pd.Series, tx: Transaction, p: float) -> list[str]:
    """Raisons lisibles, classees par effet sur la probabilite (contre-factuel : on remet la
    variable a une valeur 'habituelle' et on mesure la baisse de probabilite)."""
    cand = []
    state = (tx.merchant_state or "").strip()
    if x.foreign == 1:
        txt = f"Achat à l'étranger ({state})"
        if x.share_abroad >= 0:
            txt += f" ; {100 * x.share_abroad:.1f} % des achats passés de la carte étaient à l'étranger"
        cand.append((txt, {"foreign": 0, "share_abroad": 0.0}))
    if x.new_loc == 1 and x.share_loc >= 0:
        cand.append(("Premier achat de la carte " + ("en ligne" if x.online else f"dans ce lieu ({state})"),
                     {"new_loc": 0, "share_loc": 0.5}))
    elif 0 <= x.share_loc < 0.02:
        cand.append((f"Lieu rare pour cette carte ({100 * x.share_loc:.1f} % des achats passés)", {"share_loc": 0.5}))
    if x.amt_ratio >= 2.5:
        cand.append((f"Montant {x.amt_ratio:.1f}× la moyenne de la carte",
                     {"amt_ratio": 1.0, "amount": tx.amount / x.amt_ratio,
                      "log_amount": float(np.log1p(abs(tx.amount / x.amt_ratio)))}))
    if x.n_1h >= 2:
        cand.append((f"{int(x.n_1h)} autres transactions de la carte dans la dernière heure", {"n_1h": 0}))
    if x.n_24h >= 6:
        cand.append((f"{int(x.n_24h)} transactions de la carte sur les dernières 24 h", {"n_24h": 2, "n_1h": 0}))
    if 0 <= x.secs_prev < 300:
        cand.append((f"Seulement {int(x.secs_prev // 60)} min après la transaction précédente", {"secs_prev": 86400.0}))
    if x.err_any == 1:
        cand.append((f"Erreur signalée : {tx.errors}",
                     {c: 0 for c in FEATURES if c.startswith("err_")}))
    if x.night == 1:
        cand.append((f"Achat de nuit ({int(x.hour)} h)", {"night": 0, "hour": 14}))
    if x.online == 1:
        cand.append(("Paiement en ligne", {"online": 0}))
    if x.new_merchant == 1:
        cand.append(("Nouveau commerçant pour cette carte", {"new_merchant": 0}))
    if x.refund == 1:
        cand.append(("Montant négatif (remboursement)", {"refund": 0}))
    if not cand:
        return []
    rows = []
    for _, change in cand:
        r = x.copy()
        for k, v in change.items():
            r[k] = v
        rows.append(r)
    deltas = p - proba(pd.DataFrame(rows))
    order = np.argsort(-deltas)
    out = [cand[i][0] for i in order if deltas[i] > 0.001]
    return out[:5]


@app.get("/health")
def health():
    ok = MODEL_PATH.exists() and (STORE / "history.db").exists()
    n = 0
    if ok:
        with db() as con:
            n = con.execute("SELECT COUNT(*) FROM tx").fetchone()[0]
    m = meta() if ok else {}
    return {"status": "ok" if ok else "incomplet", "model_loaded": ok, "store_rows": n,
            "threshold": m.get("threshold"), "model_month": m.get("test"),
            "train_window": [m.get("train_from"), m.get("train_to")], "threshold_month": m.get("thr_month")}


@app.post("/predict")
def predict(tx: Transaction):
    X, n_hist = featurize(tx)
    if n_hist == 0:
        raise HTTPException(404, f"Carte {tx.user}-{tx.card} inconnue (aucun historique avant cette date).")
    p = float(proba(X)[0])
    thr = meta()["threshold"]
    actual = None
    if tx.row_id is not None:
        with db() as con:
            r = con.execute("SELECT is_fraud FROM tx WHERE row_id=?", (tx.row_id,)).fetchone()
        actual = int(r[0]) if r else None
    x = X.iloc[0]
    return {"probability": p, "threshold": thr, "threshold_month": meta()["thr_month"],
            "decision": "fraude" if p >= thr else "normale", "reasons": reasons(x, tx, p),
            "history_size": n_hist, "actual": actual,
            "features": {k: (float(v) if isinstance(v, (float, np.floating)) else int(v)) for k, v in x.items()}}


@app.get("/transactions/sample")
def sample(n: int = Query(30, ge=2, le=200), seed: int = 42):
    s = json.loads((STORE / "samples.json").read_text())
    fr = [r for r in s if r["is_fraud"]]
    no = [r for r in s if not r["is_fraud"]]
    rng = np.random.default_rng(seed)
    k = min(n // 2, len(fr))
    pick = [fr[i] for i in rng.choice(len(fr), k, replace=False)] + \
           [no[i] for i in rng.choice(len(no), min(n - k, len(no)), replace=False)]
    # identifiant commercant sur 64 bits : envoye en texte (JavaScript perd la precision au-dela de 2^53)
    return sorted(({**r, "merchant_name": str(r["merchant_name"])} for r in pick), key=lambda r: r["ts"])


def _csv(name):
    p = RES / name
    return pd.read_csv(p).replace({np.nan: None}).to_dict(orient="records") if p.exists() else []


def _json(name):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


@app.get("/metrics")
def metrics():
    data = _json("data_summary.json") or {}
    data.pop("sampled_users", None)
    return {"wf": {"sklearn": _csv("wf_sklearn.csv"), "spark": _csv("wf_spark.csv")},
            "ref": {"sklearn": _json("ref_sklearn.json"), "spark": _json("ref_spark.json")},
            "scalability": _csv("scalability.csv"), "comparison": _json("comparison.json"),
            "features_timing": {"pandas": _json("features_timing_pandas.json"),
                                "spark": _json("features_timing_spark.json")},
            "data": data}
