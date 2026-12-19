"""Entrainement scikit-learn HistGradientBoostingClassifier.

  python src/train_sklearn.py wf    # reentrainement mensuel (reprend la ou il s'est arrete)
  python src/train_sklearn.py ref   # decoupage temporel 70/15/15
"""
from __future__ import annotations

import json
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from common import PARAMS, ROOT, SEED
from features import CAT_FEATURE, FEATURES
from protocol import (best_threshold, class_weight, metrics, ref_split, spark_stop_index,
                      wf_months, wf_window)

RES = ROOT / "results"
PRED = RES / "preds"
PRED.mkdir(parents=True, exist_ok=True)


def make_model(n_iter: int = PARAMS["n_iter"]) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        loss="log_loss", learning_rate=PARAMS["learning_rate"], max_iter=n_iter,
        max_depth=PARAMS["max_depth"], max_leaf_nodes=None, min_samples_leaf=PARAMS["min_leaf"],
        max_bins=PARAMS["max_bins"], l2_regularization=0.0, early_stopping=False,
        categorical_features=[FEATURES.index(CAT_FEATURE)], random_state=SEED)


def load() -> pd.DataFrame:
    return pd.read_parquet(ROOT / "data/features/features_pd.parquet")


def fit(X, y):
    w = class_weight(y)
    sw = np.where(y == 1, w, 1.0)
    m = make_model()
    t = time.time()
    m.fit(X, y, sample_weight=sw)
    return m, time.time() - t, w


def run_wf(f: pd.DataFrame) -> None:
    out = RES / "wf_sklearn.csv"
    done = set(pd.read_csv(out).month) if out.exists() else set()
    for month in wf_months():
        if month in done:
            continue
        win = wf_window(month)
        tr = f[(f.ym >= win["train_from"]) & (f.ym <= win["train_to"])]
        th = f[f.ym == win["thr_month"]]
        te = f[f.ym == month]
        model, secs, w = fit(tr[FEATURES], tr.is_fraud.values)
        thr = best_threshold(th.is_fraud.values, model.predict_proba(th[FEATURES])[:, 1])
        p = model.predict_proba(te[FEATURES])[:, 1]
        row = {"month": month, **win, "train_rows": len(tr), "train_frauds": int(tr.is_fraud.sum()),
               "fraud_weight": w, "train_s": secs, **metrics(te.is_fraud.values, p, thr)}
        pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
        pd.DataFrame({"row_id": te.row_id.values, "y": te.is_fraud.values, "p": p}).to_parquet(
            PRED / f"sklearn_wf_{month}.parquet", index=False)
        print(f"{month} PR-AUC {row['pr_auc']:.3f} F1 {row['f1']:.3f} train {secs:.1f}s", flush=True)
        if month == wf_months()[-1]:
            joblib.dump(model, ROOT / "models/sklearn_final.joblib")
            (ROOT / "models/sklearn_final.json").write_text(json.dumps(
                {"threshold": thr, "features": FEATURES, **win, "fraud_weight": w,
                 "params": PARAMS}, indent=2))


def run_ref(f: pd.DataFrame) -> None:
    split = ref_split(f)
    split.rename_axis("row_id").reset_index().to_parquet(ROOT / "data/features/split_ref.parquet", index=False)
    f = f.set_index("row_id").join(split, how="inner")
    tr, va, te = (f[f.split == s] for s in ("train", "val", "test"))
    ytr, yva = tr.is_fraud.values, va.is_fraud.values
    w = class_weight(ytr)

    model, secs_full, _ = fit(tr[FEATURES], ytr)
    # perte de validation ponderee apres chaque arbre -> regle d'arret de Spark
    swv = np.where(yva == 1, w, 1.0)
    errs = []
    for pv in model.staged_predict_proba(va[FEATURES]):
        pv = np.clip(pv[:, 1], 1e-15, 1 - 1e-15)
        errs.append(float(np.sum(swv * -(yva * np.log(pv) + (1 - yva) * np.log(1 - pv))) / swv.sum()))
    n_trees = spark_stop_index(errs)
    final = make_model(n_trees)
    t = time.time()
    final.fit(tr[FEATURES], ytr, sample_weight=np.where(ytr == 1, w, 1.0))
    secs = time.time() - t

    pva = final.predict_proba(va[FEATURES])[:, 1]
    thr = best_threshold(yva, pva)
    p = final.predict_proba(te[FEATURES])[:, 1]
    res = {"lib": "sklearn", "train_rows": len(tr), "val_rows": len(va), "test_rows": len(te),
           "train_period": [str(tr.ts.min()), str(tr.ts.max())],
           "val_period": [str(va.ts.min()), str(va.ts.max())],
           "test_period": [str(te.ts.min()), str(te.ts.max())],
           "train_frauds": int(ytr.sum()), "val_frauds": int(yva.sum()), "fraud_weight": w,
           "n_trees": n_trees, "train_s": secs, "train_s_100_trees": secs_full,
           "val": metrics(yva, pva, thr), "test": metrics(te.is_fraud.values, p, thr)}
    (RES / "ref_sklearn.json").write_text(json.dumps(res, indent=2))
    pd.DataFrame({"row_id": te.index.values, "y": te.is_fraud.values, "p": p}).to_parquet(
        PRED / "sklearn_ref_test.parquet", index=False)
    print(json.dumps({k: res[k] for k in ("n_trees", "train_s", "test")}, indent=1))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "wf"
    data = load()
    run_ref(data) if mode == "ref" else run_wf(data)
