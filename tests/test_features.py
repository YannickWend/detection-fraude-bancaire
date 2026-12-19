"""Tests des variables : valeurs attendues + aucune fuite du futur."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features import FEATURES, compute_features  # noqa: E402

MCC = {5411: 0, 5300: 1, 7011: 2}


def tx(ts, amount, merchant=1, state="CA", mcc=5411, errors=None, fraud=0, card=0, user=0):
    return dict(user=user, card=card, ts=pd.Timestamp(ts), amount=amount, merchant_name=merchant,
                merchant_state=state, mcc=mcc, errors=errors, is_fraud=fraud)


def make(rows):
    df = pd.DataFrame(rows)
    df["row_id"] = np.arange(len(df))
    return df


BASE = [
    tx("2019-01-01 10:00", 10.0, merchant=1),
    tx("2019-01-01 10:30", 30.0, merchant=2),
    tx("2019-01-01 12:00", 20.0, merchant=1, state=None),           # en ligne
    tx("2019-01-02 03:00", 120.0, merchant=3, state="Italy", errors="Bad PIN,Technical Glitch"),
    tx("2019-01-02 03:00", 5.0, merchant=3, state="Italy"),           # meme minute
    tx("2019-01-05 09:00", -15.0, merchant=1),
]


def test_expected_values():
    f = compute_features(make(BASE), MCC).set_index("row_id")
    assert f.loc[0, "secs_prev"] == -1 and f.loc[0, "amt_ratio"] == -1 and f.loc[0, "share_loc"] == -1
    assert f.loc[1, "secs_prev"] == 1800
    assert f.loc[2, "amt_ratio"] == pytest.approx(20 / 20)             # moyenne passee (10+30)/2
    assert f.loc[2, "online"] == 1 and f.loc[2, "new_loc"] == 1
    assert f.loc[2, "n_1h"] == 0 and f.loc[2, "n_24h"] == 2              # 10:00 et 10:30 dans les 24h
    assert f.loc[1, "n_1h"] == 1
    r3 = f.loc[3]
    assert r3.foreign == 1 and r3.new_loc == 1 and r3.night == 1 and r3.share_abroad == 0
    assert r3.err_bad_pin == 1 and r3.err_glitch == 1 and r3.err_any == 1 and r3.err_cvv == 0
    assert r3.amt_ratio == pytest.approx(120 / 20)                      # 6x la moyenne passee
    assert r3.rank_day == 1 and f.loc[4, "rank_day"] == 2
    assert f.loc[4, "secs_prev"] == 0 and f.loc[4, "new_merchant"] == 0
    assert f.loc[4, "share_loc"] == pytest.approx(1 / 4)                # 1 fois Italy sur 4 passees
    assert f.loc[4, "share_abroad"] == pytest.approx(1 / 4)
    assert f.loc[5, "refund"] == 1 and f.loc[5, "new_merchant"] == 0 and f.loc[5, "dow"] == 5


def test_no_future_leakage_synthetic():
    """Modifier ou ajouter des transactions FUTURES ne change rien au passe."""
    ref = compute_features(make(BASE[:4]), MCC).set_index("row_id")[FEATURES]
    future = BASE[:4] + [
        tx("2019-01-02 03:00", 9999.0, merchant=9, state="Haiti", fraud=1),  # meme minute, apres
        tx("2019-01-02 03:30", 5000.0, merchant=8, state="Italy", fraud=1),
        tx("2019-02-01 00:00", 1.0),
    ]
    got = compute_features(make(future), MCC).set_index("row_id")[FEATURES].loc[ref.index]
    pd.testing.assert_frame_equal(ref, got)


def test_label_not_used():
    df = make(BASE)
    a = compute_features(df, MCC)[FEATURES]
    df["is_fraud"] = 1 - df["is_fraud"]
    b = compute_features(df, MCC)[FEATURES]
    pd.testing.assert_frame_equal(a, b)


def test_cards_independent():
    other = [tx("2019-01-01 10:10", 777.0, card=1, state="Italy")]
    a = compute_features(make(BASE), MCC).set_index("row_id")[FEATURES]
    b = compute_features(make(BASE + other), MCC)
    b = b[b.card == 0].set_index("row_id")[FEATURES]
    pd.testing.assert_frame_equal(a, b)


@pytest.mark.skipif(not (ROOT / "data/interim/transactions.parquet").exists(), reason="donnees absentes")
def test_no_future_leakage_real_card():
    """Sur une vraie carte : variables calculees sur l'historique tronque == historique complet."""
    df = pd.read_parquet(ROOT / "data/interim/transactions.parquet",
                         filters=[("user", "==", 0), ("card", "==", 0)])
    if df.empty:
        df = pd.read_parquet(ROOT / "data/interim/transactions.parquet").query("user == user.min() and card == 0")
    mcc = {int(m): i for i, m in enumerate(sorted(df.mcc.unique()))}
    full = compute_features(df, mcc).set_index("row_id")[FEATURES]
    cut = df.sort_values(["ts", "row_id"]).iloc[: len(df) // 2]
    part = compute_features(cut, mcc).set_index("row_id")[FEATURES]
    pd.testing.assert_frame_equal(part, full.loc[part.index])
