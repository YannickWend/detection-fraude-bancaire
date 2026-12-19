"""Entrainement Spark MLlib GBTClassifier (meme protocole que train_sklearn.py).

  python src/train_spark.py wf [cores]
  python src/train_spark.py ref [cores]
Les metriques sont calculees avec le meme code Python (protocol.metrics).
"""
from __future__ import annotations

import json
import sys
import time

import pandas as pd
from pyspark.ml.classification import GBTClassifier
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from common import PARAMS, ROOT, SEED
from features import CAT_FEATURE, FEATURES, NUM_FEATURES
from protocol import VAL_TOL, best_threshold, metrics, wf_months, wf_window
from spark_session import get_spark

RES = ROOT / "results"
PRED = RES / "preds"


def load(spark):
    n_mcc = len(json.loads((ROOT / "models/mcc_map.json").read_text())) + 1
    df = spark.read.parquet(str(ROOT / "data/features/features_spark.parquet"))
    # MCC declare comme variable categorielle (metadonnee "nominal" lue par VectorAssembler)
    df = df.select("row_id", "ym", "ts", F.col("is_fraud").cast("double").alias("label"),
                   *[F.col(c).cast("double") for c in NUM_FEATURES],
                   F.col(CAT_FEATURE).cast("double").alias(CAT_FEATURE, metadata={
                       "ml_attr": {"type": "nominal", "num_vals": n_mcc, "name": CAT_FEATURE}}))
    va = VectorAssembler(inputCols=FEATURES, outputCol="features")
    return va.transform(df).select("row_id", "ym", "ts", "label", "features").cache()


def gbt(**kw) -> GBTClassifier:
    return GBTClassifier(maxDepth=PARAMS["max_depth"], stepSize=PARAMS["learning_rate"],
                         maxIter=PARAMS["n_iter"], minInstancesPerNode=PARAMS["min_leaf"],
                         maxBins=PARAMS["max_bins"], subsamplingRate=1.0, featureSubsetStrategy="all",
                         lossType="logistic", weightCol="weight", seed=SEED, **kw)


def add_weight(df, w):
    return df.withColumn("weight", F.when(F.col("label") == 1, F.lit(w)).otherwise(F.lit(1.0)))


def weight_of(df) -> float:
    pos = df.filter("label = 1").count()
    return (df.count() - pos) / pos


def score(model, df) -> pd.DataFrame:
    return (model.transform(df).select("row_id", F.col("label").cast("int").alias("y"),
                                       vector_to_array("probability")[1].alias("p")).toPandas())


def run_wf(spark, data) -> None:
    out = RES / "wf_spark.csv"
    done = set(pd.read_csv(out).month) if out.exists() else set()
    for month in wf_months():
        if month in done:
            continue
        win = wf_window(month)
        tr = data.filter((F.col("ym") >= win["train_from"]) & (F.col("ym") <= win["train_to"]))
        w = weight_of(tr)
        tr = add_weight(tr, w).cache()
        n_tr, n_fr = tr.count(), tr.filter("label = 1").count()
        t = time.time()
        model = gbt().fit(tr)
        secs = time.time() - t
        tr.unpersist()
        th = score(model, data.filter(F.col("ym") == win["thr_month"]))
        thr = best_threshold(th.y.values, th.p.values)
        te = score(model, data.filter(F.col("ym") == month))
        row = {"month": month, **win, "train_rows": n_tr, "train_frauds": n_fr, "fraud_weight": w,
               "train_s": secs, **metrics(te.y.values, te.p.values, thr)}
        pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
        te.to_parquet(PRED / f"spark_wf_{month}.parquet", index=False)
        print(f"{month} PR-AUC {row['pr_auc']:.3f} F1 {row['f1']:.3f} train {secs:.1f}s", flush=True)
        if month == wf_months()[-1]:
            model.write().overwrite().save(str(ROOT / "models/spark/gbt_final"))


def run_ref(spark, data) -> None:
    split = spark.read.parquet(str(ROOT / "data/features/split_ref.parquet"))  # ecrit par train_sklearn ref
    d = data.join(split, "row_id")
    tr = d.filter("split = 'train'")
    w = weight_of(tr)
    trva = add_weight(d.filter("split in ('train','val')"), w) \
        .withColumn("is_val", F.col("split") == "val").cache()
    trva.count()
    t = time.time()
    model = gbt(validationIndicatorCol="is_val", validationTol=VAL_TOL).fit(trva)
    secs = time.time() - t
    trva.unpersist()
    va = score(model, d.filter("split = 'val'"))
    thr = best_threshold(va.y.values, va.p.values)
    te = score(model, d.filter("split = 'test'"))
    res = {"lib": "spark", "train_rows": tr.count(), "val_rows": len(va), "test_rows": len(te),
           "train_frauds": tr.filter("label = 1").count(), "val_frauds": int(va.y.sum()),
           "fraud_weight": w, "n_trees": model.getNumTrees, "train_s": secs,
           "val": metrics(va.y.values, va.p.values, thr), "test": metrics(te.y.values, te.p.values, thr)}
    (RES / "ref_spark.json").write_text(json.dumps(res, indent=2))
    te.to_parquet(PRED / "spark_ref_test.parquet", index=False)
    print(json.dumps({k: res[k] for k in ("n_trees", "train_s", "test")}, indent=1))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "wf"
    cores = sys.argv[2] if len(sys.argv) > 2 else "*"
    spark = get_spark(cores, app=f"train-{mode}")
    spark.sparkContext.setLogLevel("ERROR")
    data = load(spark)
    print("lignes en cache :", data.count(), flush=True)
    run_ref(spark, data) if mode == "ref" else run_wf(spark, data)
    spark.stop()
