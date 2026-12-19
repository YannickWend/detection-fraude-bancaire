"""Variables comportementales par carte - implementation pandas (reference).

Utilisee pour l'entrainement scikit-learn ET par le backend (meme code).
Toutes les variables d'une transaction sont calculees a partir des transactions
STRICTEMENT anterieures de la meme carte (ordre : ts puis row_id).

Valeur sentinelle -1 quand l'historique est vide (premiere transaction de la carte),
identique cote Spark (les arbres Spark ne gerent pas NaN).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from common import US_STATES
except ImportError:  # import depuis le backend
    from src.common import US_STATES

ERROR_TYPES = {
    "err_bad_pin": "Bad PIN",
    "err_insufficient": "Insufficient Balance",
    "err_glitch": "Technical Glitch",
    "err_card_number": "Bad Card Number",
    "err_cvv": "Bad CVV",
    "err_expiration": "Bad Expiration",
    "err_zip": "Bad Zipcode",
}

NUM_FEATURES = [
    "hour", "dow", "night", "amount", "log_amount", "refund",
    *ERROR_TYPES.keys(), "err_any",
    "secs_prev", "amt_ratio", "rank_day", "new_merchant", "new_loc",
    "online", "foreign", "share_loc", "share_abroad", "n_1h", "n_24h",
]
CAT_FEATURE = "mcc_idx"
FEATURES = NUM_FEATURES + [CAT_FEATURE]

_BIG = np.int64(1) << 32
_EPOCH = np.datetime64("1990-01-01T00:00:00")


def _window_count(card: np.ndarray, tsec: np.ndarray, k: np.ndarray, start: np.ndarray,
                  seconds: int) -> np.ndarray:
    """Nb de transactions anterieures (dans l'ordre) avec ts >= t - seconds."""
    key = card.astype(np.int64) * _BIG + tsec
    older = np.searchsorted(key, key - seconds, side="left")  # nb global avec ts < t - seconds
    return k - (older - start)


def compute_features(df: pd.DataFrame, mcc_map: dict[int, int]) -> pd.DataFrame:
    """df : colonnes de data/interim (user, card, ts, row_id, amount, merchant_name,
    merchant_state, mcc, errors, is_fraud). Retourne df trie + variables."""
    d = df.sort_values(["user", "card", "ts", "row_id"], kind="mergesort").reset_index(drop=True)
    out = pd.DataFrame({"row_id": d.row_id.values, "user": d.user.values, "card": d.card.values,
                        "ts": d.ts.values})
    if "is_fraud" in d:
        out["is_fraud"] = d.is_fraud.values.astype("int8")

    card_id = d.user.astype(np.int64).values * 16 + d.card.astype(np.int64).values
    tsec = ((d.ts.values.astype("datetime64[s]") - _EPOCH) // np.timedelta64(1, "s")).astype(np.int64)
    g = pd.Series(card_id)
    k = g.groupby(card_id).cumcount().values.astype(np.int64)          # nb de transactions passees
    start = np.arange(len(d), dtype=np.int64) - k                       # indice de debut de carte

    ts = pd.DatetimeIndex(d.ts)
    amount = d.amount.values.astype(np.float64)
    out["hour"] = ts.hour.values
    out["dow"] = ts.dayofweek.values                                     # lundi = 0
    out["night"] = (out.hour < 6).astype("int8")
    out["amount"] = amount
    out["log_amount"] = np.sign(amount) * np.log1p(np.abs(amount))
    out["refund"] = (amount < 0).astype("int8")

    err = d.errors.fillna("")
    for col, label in ERROR_TYPES.items():
        out[col] = err.str.contains(label, regex=False).astype("int8").values
    out["err_any"] = (err != "").astype("int8").values

    prev = np.empty_like(tsec)
    prev[1:] = tsec[:-1]
    out["secs_prev"] = np.where(k > 0, tsec - prev, -1).astype(np.float64)

    csum = pd.Series(amount).groupby(card_id).cumsum().values - amount
    with np.errstate(divide="ignore", invalid="ignore"):
        past_mean = np.where(k > 0, csum / np.maximum(k, 1), 0.0)
        out["amt_ratio"] = np.where((k > 0) & (past_mean > 0), amount / past_mean, -1.0)

    day = tsec // 86400
    out["rank_day"] = pd.Series(day).groupby([card_id, day]).cumcount().values + 1

    merchant = d.merchant_name.values
    out["new_merchant"] = (pd.Series(merchant).groupby([card_id, merchant]).cumcount().values == 0).astype("int8")

    state = d.merchant_state
    loc = state.fillna("ONLINE").values
    loc_k = pd.Series(loc).groupby([card_id, loc]).cumcount().values
    out["new_loc"] = (loc_k == 0).astype("int8")
    online = state.isna().values
    foreign = (~online) & ~state.isin(US_STATES).values
    out["online"] = online.astype("int8")
    out["foreign"] = foreign.astype("int8")
    with np.errstate(divide="ignore", invalid="ignore"):
        out["share_loc"] = np.where(k > 0, loc_k / np.maximum(k, 1), -1.0)
        fsum = pd.Series(foreign.astype(np.int64)).groupby(card_id).cumsum().values - foreign
        out["share_abroad"] = np.where(k > 0, fsum / np.maximum(k, 1), -1.0)

    out["n_1h"] = _window_count(card_id, tsec, k, start, 3600)
    out["n_24h"] = _window_count(card_id, tsec, k, start, 86400)

    out[CAT_FEATURE] = d.mcc.map(mcc_map).fillna(len(mcc_map)).astype("int16").values
    out["mcc"] = d.mcc.values
    out["ym"] = ts.strftime("%Y-%m")
    return out


def build_mcc_map(mcc: pd.Series) -> dict[int, int]:
    return {int(m): i for i, m in enumerate(sorted(mcc.unique()))}
