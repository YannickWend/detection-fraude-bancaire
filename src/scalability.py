"""Passage a l'echelle : temps d'entrainement selon le nombre de coeurs.

Charge de travail fixe = fenetre d'entrainement du dernier mois (2019-10), 100 arbres.
Spark : un processus local[n] par valeur de n. scikit-learn : threadpoolctl (OpenMP).
  python src/scalability.py            # tout (reprend la ou il s'est arrete)
  python src/scalability.py one spark 4
"""
from __future__ import annotations

import json
import subprocess
import sys
import time

import pandas as pd

from common import ROOT
from protocol import wf_window

CORES = [1, 2, 4, 8, 16, 24]
OUT = ROOT / "results/scalability.csv"
WIN = wf_window("2019-10")


def one_spark(n: int) -> dict:
    from pyspark.sql import functions as F
    from spark_session import get_spark
    from train_spark import add_weight, gbt, load, weight_of
    spark = get_spark(str(n), app=f"scal-{n}")
    spark.sparkContext.setLogLevel("ERROR")
    data = load(spark)
    tr = data.filter((F.col("ym") >= WIN["train_from"]) & (F.col("ym") <= WIN["train_to"]))
    tr = add_weight(tr, weight_of(tr)).cache()
    rows = tr.count()
    t = time.time()
    gbt().fit(tr)
    secs = time.time() - t
    spark.stop()
    return {"lib": "spark", "cores": n, "rows": rows, "train_s": secs}


def one_sklearn(n: int) -> dict:
    import numpy as np
    from threadpoolctl import threadpool_limits
    from features import FEATURES
    from train_sklearn import fit
    f = pd.read_parquet(ROOT / "data/features/features_pd.parquet", columns=FEATURES + ["is_fraud", "ym"])
    tr = f[(f.ym >= WIN["train_from"]) & (f.ym <= WIN["train_to"])]
    with threadpool_limits(limits=n):
        _, secs, _ = fit(tr[FEATURES], tr.is_fraud.values)
    return {"lib": "sklearn", "cores": n, "rows": len(tr), "train_s": secs}


def main():
    done = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=["lib", "cores"])
    for lib in ("sklearn", "spark"):
        for n in CORES:
            if ((done.lib == lib) & (done.cores == n)).any():
                continue
            r = subprocess.run([sys.executable, __file__, "one", lib, str(n)], capture_output=True, text=True)
            line = [l for l in r.stdout.splitlines() if l.startswith("{")]
            if not line:
                print(r.stderr[-2000:]); raise SystemExit(f"echec {lib} {n}")
            row = json.loads(line[-1])
            pd.DataFrame([row]).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
            print(row, flush=True)
    d = pd.read_csv(OUT)
    base = d[d.cores == 1].set_index("lib").train_s
    d["speedup"] = d.apply(lambda r: base[r.lib] / r.train_s, axis=1)
    d["efficiency"] = d.speedup / d.cores
    d.to_csv(OUT, index=False)
    print(d)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "one":
        fn = one_spark if sys.argv[2] == "spark" else one_sklearn
        print(json.dumps(fn(int(sys.argv[3]))))
    else:
        main()
