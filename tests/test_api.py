"""Tests de l'API (necessitent models/sklearn_final.joblib et backend/store/)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
pytestmark = pytest.mark.skipif(
    not ((ROOT / "models/sklearn_final.joblib").exists() and (ROOT / "backend/store/history.db").exists()),
    reason="modele ou magasin absent (lancer l'entrainement puis src/build_store.py)")

from fastapi.testclient import TestClient  # noqa: E402

from backend.app import app  # noqa: E402

client = TestClient(app)


def test_health():
    r = client.get("/health").json()
    assert r["status"] == "ok" and r["store_rows"] > 0 and 0 < r["threshold"] < 1


def test_sample_has_both_classes():
    s = client.get("/transactions/sample?n=20").json()
    assert len(s) == 20 and {0, 1} <= {x["is_fraud"] for x in s}


def _body(s):
    return {k: s[k] for k in ("user", "card", "ts", "amount", "merchant_name", "merchant_city",
                              "merchant_state", "zip", "mcc", "use_chip", "errors", "row_id")}


def test_predict_real_transactions():
    s = client.get("/transactions/sample?n=40").json()
    for tx in s:
        r = client.post("/predict", json=_body(tx))
        assert r.status_code == 200, r.text
        j = r.json()
        assert 0 <= j["probability"] <= 1
        assert j["decision"] == ("fraude" if j["probability"] >= j["threshold"] else "normale")
        assert j["actual"] == tx["is_fraud"] and isinstance(j["reasons"], list) and len(j["reasons"]) <= 5


def test_predict_matches_offline_features():
    """Les variables recalculees par l'API = celles du jeu d'entrainement (meme row_id)."""
    import pandas as pd
    from features import FEATURES
    s = client.get("/transactions/sample?n=10").json()
    ids = [x["row_id"] for x in s]
    ref = pd.read_parquet(ROOT / "data/features/features_pd.parquet", columns=["row_id"] + FEATURES,
                          filters=[("row_id", "in", ids)]).set_index("row_id")
    for tx in s:
        got = client.post("/predict", json=_body(tx)).json()["features"]
        for c in FEATURES:
            assert got[c] == pytest.approx(float(ref.loc[tx["row_id"], c]), rel=1e-9, abs=1e-9), c


def test_history_is_past_only():
    """L'historique utilise ne contient que des transactions anterieures (jamais la transaction ni la suite)."""
    from backend.app import Transaction, history
    tx = client.get("/transactions/sample?n=10").json()[0]
    h = history(Transaction(**_body(tx)))
    t = pd_ts(tx["ts"])
    assert len(h) > 0 and tx["row_id"] not in set(h.row_id)
    assert ((h.ts < t) | ((h.ts == t) & (h.row_id < tx["row_id"]))).all()
    h2 = history(Transaction(**{**_body(tx), "row_id": None}))
    assert (h2.ts < t).all()


def pd_ts(s):
    import pandas as pd
    return pd.Timestamp(s)


def test_unknown_card_404():
    r = client.post("/predict", json={"user": 99999, "card": 0, "ts": "2019-10-01T10:00:00",
                                      "amount": 10, "mcc": 5411})
    assert r.status_code == 404


def test_abroad_reason():
    """Achat a l'etranger, gros montant, sur une carte reelle -> raison 'etranger' presente."""
    tx = [x for x in client.get("/transactions/sample?n=40").json() if not x["is_fraud"]][0]
    body = {**_body(tx), "row_id": None, "merchant_state": "Italy", "merchant_city": "Rome",
            "amount": 900.0, "use_chip": "Chip Transaction"}
    j = client.post("/predict", json=body).json()
    assert any("étranger" in r for r in j["reasons"])


def test_metrics():
    m = client.get("/metrics").json()
    assert len(m["wf"]["sklearn"]) == 21 and m["ref"]["sklearn"]["test"]["pr_auc"] > 0
