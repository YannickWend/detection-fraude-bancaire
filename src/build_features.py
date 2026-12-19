"""Calcule les variables (pandas) -> data/features/features_pd.parquet.

Usage : python src/build_features.py
"""
import json
import time

import pandas as pd

from common import ROOT
from features import build_mcc_map, compute_features

t0 = time.time()
df = pd.read_parquet(ROOT / "data/interim/transactions.parquet")
t1 = time.time()
mcc_map = build_mcc_map(df.mcc)
(ROOT / "models").mkdir(exist_ok=True)
(ROOT / "models/mcc_map.json").write_text(json.dumps(mcc_map))
f = compute_features(df, mcc_map)
t2 = time.time()
f.to_parquet(ROOT / "data/features/features_pd.parquet", index=False)
t3 = time.time()
timing = {"read_s": round(t1 - t0, 1), "features_s": round(t2 - t1, 1), "write_s": round(t3 - t2, 1),
          "rows": int(len(f)), "n_mcc": len(mcc_map)}
(ROOT / "results/features_timing_pandas.json").write_text(json.dumps(timing, indent=2))
print(timing)
