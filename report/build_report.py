"""Construit le rapport d'une page (report/rapport.html -> rapport.pdf).
Tous les chiffres sont lus dans results/ ; aucun chiffre n'est ecrit a la main.
  python report/build_report.py      (WSL, venv du pipeline)
Puis PDF : voir README (Edge/Chrome headless --print-to-pdf).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features import FEATURES  # noqa: E402
RES, OUT = ROOT / "results", ROOT / "report"
C1, C2 = "#257de0", "#f47230"

ds = json.loads((RES / "data_summary.json").read_text())
cmp_ = json.loads((RES / "comparison.json").read_text())
parity = json.loads((RES / "feature_parity.json").read_text())
ftp = json.loads((RES / "features_timing_pandas.json").read_text())
fts = json.loads((RES / "features_timing_spark.json").read_text())
prof = pd.read_csv(RES / "fraud_profile_by_year.csv").set_index("ts")
wf = {l: pd.read_csv(RES / f"wf_{l}.csv").set_index("month") for l in ("sklearn", "spark")}
ref = {l: json.loads((RES / f"ref_{l}.json").read_text()) for l in ("sklearn", "spark")}
sc = pd.read_csv(RES / "scalability.csv")

fr = lambda x, d=3: f"{x:.{d}f}".replace(".", ",")
pc = lambda x, d=1: f"{100 * x:.{d}f}".replace(".", ",") + " %"
ent = lambda n: f"{n:,}".replace(",", " ")
sec = lambda s: f"{s / 60:.1f} min".replace(".", ",") if s >= 60 else f"{s:.1f} s".replace(".", ",")

# --- figures --------------------------------------------------------------
plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(4.1, 1.75))
months = wf["sklearn"].index
ax.plot(range(len(months)), wf["sklearn"].pr_auc, "o-", ms=2.5, lw=1.4, color=C1, label="scikit-learn HGB")
ax.plot(range(len(months)), wf["spark"].pr_auc, "s-", ms=2.5, lw=1.4, color=C2, label="Spark MLlib GBT")
ax.set_xticks(range(0, len(months), 3)); ax.set_xticklabels([m[2:].replace("-", "/") for m in months[::3]])
ax.set_ylim(0, 1); ax.set_ylabel("PR-AUC"); ax.grid(axis="y", alpha=.3); ax.legend(frameon=False, loc="lower right")
fig.tight_layout(pad=0.3); fig.savefig(OUT / "fig_pr_auc.png", dpi=300); plt.close(fig)

fig, ax = plt.subplots(figsize=(2.6, 1.75))
for lib, c, lab in (("sklearn", C1, "scikit-learn"), ("spark", C2, "Spark")):
    d = sc[sc.lib == lib].sort_values("cores")
    ax.plot(d.cores, d.speedup, "o-", ms=2.5, lw=1.4, color=c, label=lab)
ax.set_xscale("log", base=2); ax.set_xticks(sorted(sc.cores.unique())); ax.set_xticklabels(sorted(sc.cores.unique()))
ax.set_xlabel("cœurs"); ax.set_ylabel("accélération (×)"); ax.grid(alpha=.3); ax.legend(frameon=False)
fig.tight_layout(pad=0.3); fig.savefig(OUT / "fig_scal.png", dpi=300); plt.close(fig)

# --- chiffres --------------------------------------------------------------
S, F = ds["sample"], ds["full_dataset"]
m = {l: cmp_[l]["wf_mean"] for l in ("sklearn", "spark")}
pool = {l: cmp_[l]["wf_pooled"] for l in ("sklearn", "spark")}
diff = cmp_["wf_monthly_diff"]
n_months = len(months)
per_month = {l: wf[l].train_s.mean() for l in wf}
ratio = per_month["spark"] / per_month["sklearn"]
s1 = sc.set_index(["lib", "cores"]).train_s
best_spark = sc[sc.lib == "spark"].sort_values("train_s").iloc[0]
best_skl = sc[sc.lib == "sklearn"].sort_values("train_s").iloc[0]
maxc = int(sc.cores.max())
sp = sc[sc.lib == "spark"].sort_values("cores")
plateau = int(sp[sp.speedup >= 0.97 * best_spark.speedup].cores.min())
y16, y17, y19 = prof.loc[2016], prof.loc[2017], prof.loc[2019]
feb = {l: wf[l].loc[months[0]] for l in wf}


def row(lib, label, proto, t, train_s, extra=""):
    return (f"<tr><td>{label}</td><td>{proto}{extra}</td><td>{fr(t['pr_auc'])}</td><td>{fr(t['roc_auc'])}</td>"
            f"<td>{pc(t['precision'])}</td><td>{pc(t['recall'])}</td><td>{fr(t['f1'])}</td>"
            f"<td>{ent(int(t['alerts']))}</td><td>{sec(train_s)}</td></tr>")


rows = "".join([
    row("sklearn", "scikit-learn", "Mensuel, moy. 21 mois", m["sklearn"], cmp_["sklearn"]["wf_train_s_total"]),
    row("spark", "Spark MLlib", "Mensuel, moy. 21 mois", m["spark"], cmp_["spark"]["wf_train_s_total"]),
    row("sklearn", "scikit-learn", "70/15/15 figé", ref["sklearn"]["test"], ref["sklearn"]["train_s"], f" ({ref['sklearn']['n_trees']} arbres)"),
    row("spark", "Spark MLlib", "70/15/15 figé", ref["spark"]["test"], ref["spark"]["train_s"], f" ({ref['spark']['n_trees']} arbres)"),
])
# alertes mensuelles = somme des 21 mois (pas une moyenne)
rows = rows.replace(f"<td>{ent(int(m['sklearn']['alerts']))}</td>", f"<td>{ent(int(wf['sklearn'].alerts.sum()))}</td>", 1)
rows = rows.replace(f"<td>{ent(int(m['spark']['alerts']))}</td>", f"<td>{ent(int(wf['spark'].alerts.sum()))}</td>", 1)

html = f"""<!doctype html><html lang="fr"><head><meta charset="utf-8">
<title>Détection de fraude bancaire : scikit-learn contre Spark MLlib</title>
<style>
@page {{ size: A4; margin: 11mm 12mm 10mm 12mm; }}
body {{ font-family: 'Segoe UI', 'DejaVu Sans', sans-serif; font-size: 8.6pt; line-height: 1.32; color: #161616; margin: 0; }}
header {{ display: flex; justify-content: space-between; align-items: flex-end; border-bottom: 2px solid #0f62fe; padding-bottom: 3px; margin-bottom: 5px; }}
h1 {{ font-size: 14pt; font-weight: 600; margin: 0; }}
.who {{ font-size: 7.6pt; color: #525252; text-align: right; }}
h2 {{ font-size: 9.6pt; color: #0f62fe; margin: 6px 0 2px; }}
p {{ margin: 2px 0 3px; text-align: justify; }}
table {{ border-collapse: collapse; width: 100%; font-size: 7.8pt; margin: 3px 0; }}
th, td {{ border-bottom: 1px solid #e0e0e0; padding: 2px 4px; text-align: right; }}
th {{ background: #f4f4f4; font-weight: 600; }}
td:first-child, td:nth-child(2), th:first-child, th:nth-child(2) {{ text-align: left; }}
.figs {{ display: flex; gap: 6px; align-items: flex-start; }}
.figs figure {{ margin: 0; }} .figs img {{ width: 100%; }}
figcaption {{ font-size: 7pt; color: #525252; }}
ul {{ margin: 2px 0 3px 14px; padding: 0; }} li {{ margin: 1px 0; }}
footer {{ margin-top: 5px; border-top: 1px solid #e0e0e0; padding-top: 2px; font-size: 6.8pt; color: #525252; display: flex; justify-content: space-between; }}
b.k {{ color: #0f62fe; }}
</style></head><body>
<header><h1>Détection de fraude bancaire : scikit-learn contre Spark MLlib</h1>
<div class="who">Créé par Mohamed Chihaoui<br>Big Data 3TEL – ENIT</div></header>

<h2>1. Données et protocole</h2>
<p><b>IBM Credit Card Transactions</b> (Kaggle) : {ent(F['rows'])} transactions synthétiques, {ent(F['users'])} clients,
de {F['first_ts'][:4]} à {F['last_ts'][5:7]}/{F['last_ts'][:4]}, {fr(F['fraud_rate_pct'])} % de fraudes. Échantillon : 30 % des clients tirés avec la graine 42
(par client, jamais par ligne), soit {ent(S['rows'])} transactions et {ent(S['frauds'])} fraudes. Dernière fraude le {S['last_fraud_ts'][:10]} :
l'évaluation s'arrête en octobre 2019. {len(FEATURES)} variables par carte, calculées <b>uniquement sur le passé</b> (montant / moyenne passée,
nouveau lieu, étranger, part des achats passés à l'étranger, nombre de transactions sur 1 h et 24 h, erreurs, MCC…).
Elles sont calculées avec pandas et avec les fonctions de fenêtre Spark : <b>identiques sur les {ent(parity['rows'])} lignes</b>
(pandas {sec(ftp['features_s'])}, Spark {sec(fts['features_plus_write_s'])}).</p>
<p><b>Même protocole pour les deux bibliothèques</b> : HistGradientBoostingClassifier (scikit-learn 1.6.1) contre GBTClassifier
(PySpark 4.0.1) ; profondeur 6, taux 0,1, 100 arbres, 20 exemples minimum par feuille ; poids des fraudes = normales / fraudes.
<b>Réentraînement mensuel</b> (principal) : pour chaque mois M de 02/2018 à 10/2019 ({n_months} mois), entraînement sur M−26…M−3,
seuil = F1 maximal sur M−2, test sur M. <b>Référence</b> : découpage temporel 70/15/15 (validation = arrêt anticipé + seuil).</p>

<h2>2. Résultats (période de test)</h2>
<table><tr><th>Bibliothèque</th><th>Protocole</th><th>PR-AUC</th><th>ROC-AUC</th><th>Précision</th><th>Rappel</th><th>F1</th><th>Alertes</th><th>Entraînement</th></tr>
{rows}</table>
<div class="figs">
<figure style="flex:1.6"><img src="fig_pr_auc.png" alt="PR-AUC par mois"><figcaption>PR-AUC par mois (réentraînement mensuel).</figcaption></figure>
<figure style="flex:1"><img src="fig_scal.png" alt="Accélération selon le nombre de cœurs"><figcaption>Accélération de l'entraînement (fenêtre d'octobre 2019, {ent(int(sc.rows.iloc[0]))} lignes, 100 arbres).</figcaption></figure>
</div>

<h2>3. Analyse</h2>
<ul>
<li><b>Qualité proche, léger avantage scikit-learn</b> : PR-AUC moyenne {fr(m['sklearn']['pr_auc'])} contre {fr(m['spark']['pr_auc'])} ;
scikit-learn gagne {diff['sklearn_better_months']} mois sur {n_months}, écart moyen {fr(diff['pr_auc_mean_abs_diff'])}, corrélation des courbes
{fr(diff['pr_auc_corr'], 2)}. Les réglages sont alignés mais les algorithmes diffèrent (histogrammes et pas de Newton côté
scikit-learn, gradient du premier ordre côté Spark). Toutes prédictions confondues, Spark est plus précis
({pc(pool['spark']['precision'])} contre {pc(pool['sklearn']['precision'])}) : en 02/2018, le seuil de scikit-learn, choisi en 12/2017,
déclenche {ent(int(feb['sklearn'].alerts))} alertes pour {int(feb['sklearn'].frauds)} fraudes.</li>
<li><b>Temps</b> : {sec(per_month['sklearn'])} par mois avec scikit-learn contre {sec(per_month['spark'])} avec Spark, soit
<b class="k">{fr(ratio, 0)}× plus rapide</b> sur une machine (i9, 16 cœurs / 24 threads ; environ 1 M de lignes par fenêtre).</li>
<li><b>Passage à l'échelle</b> : scikit-learn atteint ×{fr(best_skl.speedup, 1)} ({int(best_skl.cores)} cœurs) ; Spark plafonne à
×{fr(best_spark.speedup, 1)} dès {plateau} cœurs puis ralentit ({sec(s1[('spark', maxc)])} à {maxc} cœurs contre
{sec(best_spark.train_s)}) : à ce volume, la coordination des tâches à chaque niveau d'arbre domine le calcul. Spark se justifie
quand les données ne tiennent plus sur une machine, pas ici.</li>
<li><b>Dérive des fraudes</b> : {pc(y16.pct_online / 100, 0)} des fraudes de 2016 sont en ligne ; en 2019, {pc(y19.pct_chip / 100, 0)} passent
par la puce et {pc(y19.pct_foreign / 100, 0)} à l'étranger (Italie en tête). Le modèle figé s'effondre (PR-AUC {fr(ref['sklearn']['test']['pr_auc'])} /
{fr(ref['spark']['test']['pr_auc'])}) ; le réentraînement mensuel est indispensable, quelle que soit la bibliothèque.</li>
</ul>

<h2>4. Conclusion</h2>
<p>À données, variables, découpages et réglages identiques, les deux bibliothèques donnent des modèles de qualité comparable
(scikit-learn légèrement devant en PR-AUC, Spark plus économe en alertes). Pour {ent(S['rows'])} transactions sur une machine,
<b>scikit-learn est le bon choix</b> : il est bien plus rapide et sert directement l'application (FastAPI + React). Spark reste l'outil
pour la préparation et l'entraînement distribués à plus grande échelle (étapes Elasticsearch / Kibana à suivre).
Limites : données synthétiques, quelques dizaines de fraudes par mois de test (scores bruités), Spark mesuré en mode local.</p>
<footer><span>Big Data 3TEL – ENIT</span><span>Chiffres : results/*.csv, *.json · code : src/</span></footer>
</body></html>"""
(OUT / "rapport.html").write_text(html, encoding="utf-8")
print("rapport.html ecrit")
