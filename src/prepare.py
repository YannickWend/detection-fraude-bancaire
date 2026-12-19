"""Etape 1 - preparation des donnees.

- lit le CSV brut (24,4 M lignes) avec pyarrow
- tire 30 % des clients (SEED = 42), echantillonnage PAR CLIENT
- nettoie les colonnes, construit un horodatage, garde l'ordre d'origine (row_id)
- ecrit data/interim/transactions.parquet (trie par user, card, ts, row_id)
- ecrit results/data_summary.json + results/monthly_counts.csv

Usage : python src/prepare.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from common import ROOT, SEED, FRACTION, US_STATES

RAW = ROOT / "data/raw/credit_card_transactions-ibm_v2.csv"
OUT = ROOT / "data/interim/transactions.parquet"
RES = ROOT / "results"


def read_raw() -> pd.DataFrame:
    types = {
        "User": pa.int32(), "Card": pa.int8(), "Year": pa.int16(), "Month": pa.int8(),
        "Day": pa.int8(), "Time": pa.string(), "Amount": pa.string(), "Use Chip": pa.string(),
        "Merchant Name": pa.int64(), "Merchant City": pa.string(), "Merchant State": pa.string(),
        "Zip": pa.float64(), "MCC": pa.int32(), "Errors?": pa.string(), "Is Fraud?": pa.string(),
    }
    t = pacsv.read_csv(RAW, convert_options=pacsv.ConvertOptions(column_types=types,
                                                                strings_can_be_null=True))
    return t.to_pandas()


def summarize(df: pd.DataFrame) -> dict:
    fr = df[df.is_fraud == 1]
    last = fr.ts.max()
    return {
        "rows": int(len(df)),
        "users": int(df.user.nunique()),
        "cards": int(df[["user", "card"]].drop_duplicates().shape[0]),
        "frauds": int(len(fr)),
        "fraud_rate_pct": round(100 * len(fr) / len(df), 4),
        "first_ts": str(df.ts.min()),
        "last_ts": str(df.ts.max()),
        "first_fraud_ts": str(fr.ts.min()),
        "last_fraud_ts": str(last),
        "rows_after_last_fraud_month": int((df.ts >= (last + pd.offsets.MonthBegin(1)).normalize()).sum()),
    }


def main() -> None:
    t0 = time.time()
    raw = read_raw()
    print(f"lu {len(raw):,} lignes en {time.time()-t0:.0f}s")
    raw["row_id"] = np.arange(len(raw), dtype=np.int64)

    df = pd.DataFrame({
        "row_id": raw.row_id,
        "user": raw["User"].astype("int32"),
        "card": raw["Card"].astype("int8"),
        "year": raw["Year"].astype("int16"),
        "month": raw["Month"].astype("int8"),
        "day": raw["Day"].astype("int8"),
        "time": raw["Time"],
        "amount": raw["Amount"].str.replace("$", "", regex=False).astype("float64"),
        "use_chip": raw["Use Chip"],
        "merchant_name": raw["Merchant Name"],
        "merchant_city": raw["Merchant City"],
        "merchant_state": raw["Merchant State"],
        "zip": raw["Zip"],
        "mcc": raw["MCC"].astype("int32"),
        "errors": raw["Errors?"],
        "is_fraud": (raw["Is Fraud?"] == "Yes").astype("int8"),
    })
    del raw
    hm = df.time.str.split(":", expand=True).astype("int16")
    df["ts"] = pd.to_datetime(dict(year=df.year, month=df.month, day=df.day,
                                   hour=hm[0], minute=hm[1]))

    full = summarize(df)
    print("complet :", full)

    users = np.sort(df.user.unique())
    rng = np.random.default_rng(SEED)
    keep = np.sort(rng.choice(users, size=int(round(FRACTION * len(users))), replace=False))
    s = df[df.user.isin(keep)].sort_values(["user", "card", "ts", "row_id"]).reset_index(drop=True)
    del df
    samp = summarize(s)
    print("echantillon :", samp)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(s, preserve_index=False), OUT, compression="zstd",
                   row_group_size=1_000_000, coerce_timestamps="us")  # Spark ne lit pas les ns

    # comptages mensuels + type de fraude (derive)
    s["ym"] = s.ts.dt.to_period("M").astype(str)
    s["online"] = s.merchant_state.isna()
    s["foreign"] = s.merchant_state.notna() & ~s.merchant_state.isin(US_STATES)
    s["chip"] = s.use_chip.str.startswith("Chip")
    monthly = s.groupby("ym").agg(rows=("is_fraud", "size"), frauds=("is_fraud", "sum")).reset_index()
    monthly.to_csv(RES / "monthly_counts.csv", index=False)

    fr = s[s.is_fraud == 1]
    by_year = fr.groupby(fr.ts.dt.year).agg(
        frauds=("is_fraud", "size"),
        pct_online=("online", lambda x: round(100 * x.mean(), 1)),
        pct_chip=("chip", lambda x: round(100 * x.mean(), 1)),
        pct_foreign=("foreign", lambda x: round(100 * x.mean(), 1)),
    )
    rows_by_year = s.groupby(s.ts.dt.year).size()
    by_year["rows"] = rows_by_year.reindex(by_year.index)
    by_year.to_csv(RES / "fraud_profile_by_year.csv")
    top_foreign = fr[fr.foreign].merchant_state.value_counts().head(5).to_dict()

    summary = {
        "seed": SEED, "fraction_customers": FRACTION,
        "sampled_users": [int(u) for u in keep],
        "full_dataset": full, "sample": samp,
        "eval_end": "2019-10",
        "frauds_nov2019_feb2020_sample": int(fr[fr.ts >= "2019-11-01"].shape[0]),
        "rows_nov2019_feb2020_sample": int((s.ts >= "2019-11-01").sum()),
        "top_foreign_fraud_states_sample": {k: int(v) for k, v in top_foreign.items()},
        "prep_seconds": round(time.time() - t0, 1),
    }
    (RES / "data_summary.json").write_text(json.dumps(summary, indent=2))
    print(by_year.tail(12))
    print("termine en", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
