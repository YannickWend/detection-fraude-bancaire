"""Protocole commun aux deux bibliotheques : decoupages, poids, seuil, metriques."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

EVAL_END = "2019-10"           # aucune fraude apres octobre 2019
WF_FIRST, WF_LAST = "2018-02", "2019-10"
TRAIN_MONTHS = 24
VAL_TOL = 0.01                 # regle d'arret anticipe de Spark (validationTol)


def wf_months() -> list[str]:
    return [str(p) for p in pd.period_range(WF_FIRST, WF_LAST, freq="M")]


def wf_window(month: str) -> dict:
    """Mois M : entrainement M-26..M-3 (24 mois), seuil sur M-2, M-1 ignore (delai d'etiquette)."""
    m = pd.Period(month, "M")
    return {"train_from": str(m - 26), "train_to": str(m - 3), "thr_month": str(m - 2), "test": month}


def class_weight(y: np.ndarray) -> float:
    pos = int(y.sum())
    return (len(y) - pos) / pos


def best_threshold(y: np.ndarray, p: np.ndarray) -> float:
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    return float(thr[int(np.argmax(f1))])


def metrics(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    pred = p >= thr
    tp = int((pred & (y == 1)).sum())
    alerts = int(pred.sum())
    frauds = int(y.sum())
    prec = tp / alerts if alerts else 0.0
    rec = tp / frauds if frauds else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"n": int(len(y)), "frauds": frauds, "pr_auc": float(average_precision_score(y, p)),
            "roc_auc": float(roc_auc_score(y, p)), "threshold": float(thr), "alerts": alerts, "tp": tp,
            "precision": prec, "recall": rec, "f1": f1}


def ref_split(f: pd.DataFrame) -> pd.Series:
    """Decoupage temporel 70/15/15 sur les lignes <= EVAL_END, ordre (ts, row_id)."""
    d = f.loc[f.ym <= EVAL_END, ["row_id", "ts"]].sort_values(["ts", "row_id"], kind="mergesort")
    n = len(d)
    lab = np.empty(n, dtype=object)
    a, b = int(0.70 * n), int(0.85 * n)
    lab[:a], lab[a:b], lab[b:] = "train", "val", "test"
    return pd.Series(lab, index=d.row_id.values, name="split")


def spark_stop_index(errors: list[float]) -> int:
    """Nombre d'arbres retenus selon la regle de Spark GradientBoostedTrees.runWithValidation.
    errors[i] = perte de validation (log-loss ponderee) avec i+1 arbres.
    Spark utilise 2*logloss ; la regle equivalente sur logloss a un plancher de 0.005."""
    best, best_m = errors[0], 1
    for m in range(1, len(errors)):
        cur = errors[m]
        if best - cur < VAL_TOL * max(cur, 0.005):
            break
        if cur < best:
            best, best_m = cur, m + 1
    return best_m
