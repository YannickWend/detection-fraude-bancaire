"""Verifie que les variables pandas et Spark sont identiques (meme ligne = meme row_id).
Ecrit results/feature_parity.json.
"""
import json

import numpy as np
import pandas as pd

from common import ROOT
from features import FEATURES

a = pd.read_parquet(ROOT / "data/features/features_pd.parquet").set_index("row_id").sort_index()
b = pd.read_parquet(ROOT / "data/features/features_spark.parquet").set_index("row_id").sort_index()
assert a.index.equals(b.index), "row_id differents"
rep = {"rows": int(len(a)), "label_equal": bool((a.is_fraud.values == b.is_fraud.values).all()),
       "ym_equal": bool((a.ym.values == b.ym.values).all()), "features": {}}
for c in FEATURES:
    x, y = a[c].to_numpy(float), b[c].to_numpy(float)
    close = np.isclose(x, y, rtol=1e-9, atol=1e-9)
    rep["features"][c] = {"mismatch": int((~close).sum()), "max_abs_diff": float(np.nanmax(np.abs(x - y)))}
rep["all_equal"] = bool(all(v["mismatch"] == 0 for v in rep["features"].values())
                        and rep["label_equal"] and rep["ym_equal"])
(ROOT / "results/feature_parity.json").write_text(json.dumps(rep, indent=2))
bad = {k: v for k, v in rep["features"].items() if v["mismatch"]}
print("all_equal:", rep["all_equal"], "| mismatches:", bad or "none")
