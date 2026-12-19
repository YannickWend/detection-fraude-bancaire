"""Synthese scikit-learn vs Spark -> results/comparison.json, results/comparison_table.csv, figures.

Moyennes du reentrainement mensuel = moyenne des 21 mois + metriques sur l'ensemble des mois
(predictions concatenees, chaque mois avec son propre seuil).
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from common import ROOT

RES = ROOT / "results"
FIG = RES / "figures"
FIG.mkdir(exist_ok=True)


def pooled(lib: str, wf: pd.DataFrame) -> dict:
    parts = []
    for _, r in wf.iterrows():
        p = pd.read_parquet(RES / f"preds/{lib}_wf_{r.month}.parquet")
        p["alert"] = p.p >= r.threshold
        parts.append(p)
    d = pd.concat(parts)
    tp = int((d.alert & (d.y == 1)).sum()); alerts = int(d.alert.sum()); fr = int(d.y.sum())
    prec, rec = tp / alerts, tp / fr
    return {"frauds": fr, "alerts": alerts, "tp": tp, "precision": prec, "recall": rec,
            "f1": 2 * prec * rec / (prec + rec),
            "pr_auc_pooled": float(average_precision_score(d.y, d.p))}


def main():
    out, rows = {}, []
    wfs = {}
    for lib in ("sklearn", "spark"):
        wf = pd.read_csv(RES / f"wf_{lib}.csv").sort_values("month")
        wfs[lib] = wf
        ref = json.loads((RES / f"ref_{lib}.json").read_text())
        pool = pooled(lib, wf)
        out[lib] = {"wf_months": len(wf), "wf_mean": wf[["pr_auc", "roc_auc", "precision", "recall", "f1",
                                                        "alerts", "train_s"]].mean().to_dict(),
                    "wf_train_s_total": float(wf.train_s.sum()), "wf_pooled": pool, "ref": ref}
        rows.append({"lib": lib, "split": "mensuel (moy. 21 mois)", "pr_auc": wf.pr_auc.mean(),
                     "roc_auc": wf.roc_auc.mean(), "precision": wf.precision.mean(), "recall": wf.recall.mean(),
                     "f1": wf.f1.mean(), "alerts": wf.alerts.sum(), "train_s": wf.train_s.sum()})
        t = ref["test"]
        rows.append({"lib": lib, "split": "70/15/15 (fige)", "pr_auc": t["pr_auc"], "roc_auc": t["roc_auc"],
                     "precision": t["precision"], "recall": t["recall"], "f1": t["f1"],
                     "alerts": t["alerts"], "train_s": ref["train_s"]})
    a, b = wfs["sklearn"].set_index("month"), wfs["spark"].set_index("month")
    out["wf_monthly_diff"] = {"pr_auc_mean_abs_diff": float((a.pr_auc - b.pr_auc).abs().mean()),
                              "sklearn_better_months": int((a.pr_auc > b.pr_auc).sum()),
                              "pr_auc_corr": float(np.corrcoef(a.pr_auc, b.pr_auc)[0, 1])}
    pd.DataFrame(rows).to_csv(RES / "comparison_table.csv", index=False)
    (RES / "comparison.json").write_text(json.dumps(out, indent=2))

    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(a.index, a.pr_auc, "o-", label="scikit-learn HGB", color="#0f62fe")
    ax.plot(b.index, b.pr_auc, "s--", label="Spark MLlib GBT", color="#da1e28")
    ax.set_ylabel("PR-AUC"); ax.set_ylim(0, 1); ax.grid(alpha=.3); ax.legend()
    ax.set_xticks(range(0, len(a), 2)); ax.set_xticklabels(a.index[::2], rotation=45, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "pr_auc_monthly.png", dpi=200)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(out["wf_monthly_diff"])


if __name__ == "__main__":
    main()
