"""Memes variables que features.py, calculees avec les fonctions de fenetre Spark.

Lit data/interim/transactions.parquet, ecrit data/features/features_spark.parquet.
Usage : python src/features_spark.py
"""
import json
import time

from pyspark.sql import Window
from pyspark.sql import functions as F

from common import ROOT, US_STATES
from features import ERROR_TYPES
from spark_session import get_spark

EPOCH_1990 = 631152000  # secondes unix du 1990-01-01


def compute_features_spark(spark, df):
    mcc_map = json.loads((ROOT / "models/mcc_map.json").read_text())
    mcc_df = spark.createDataFrame([(int(k), int(v)) for k, v in mcc_map.items()], ["mcc", "mcc_idx"])

    hh = F.split("time", ":").getItem(0).cast("int")
    mm = F.split("time", ":").getItem(1).cast("int")
    d = (df.drop("ts")
         .withColumn("card_id", F.col("user").cast("long") * 16 + F.col("card").cast("long"))
         .withColumn("ts", F.make_timestamp("year", "month", "day", hh, mm, F.lit(0)))
         .withColumn("tsec", F.unix_timestamp("ts") - F.lit(EPOCH_1990))
         .withColumn("loc", F.coalesce("merchant_state", F.lit("ONLINE")))
         .withColumn("online", F.col("merchant_state").isNull().cast("int"))
         .withColumn("foreign", (F.col("merchant_state").isNotNull()
                                 & ~F.col("merchant_state").isin(list(US_STATES))).cast("int"))
         .withColumn("day_n", F.floor(F.col("tsec") / 86400)))

    w = Window.partitionBy("card_id").orderBy("tsec", "row_id")
    past = w.rowsBetween(Window.unboundedPreceding, -1)
    k = F.row_number().over(w) - 1
    d = d.withColumn("k", k)

    def older(seconds):  # nb de transactions de la carte avec ts < t - seconds
        wr = Window.partitionBy("card_id").orderBy("tsec").rangeBetween(Window.unboundedPreceding, -seconds - 1)
        return F.coalesce(F.count(F.lit(1)).over(wr), F.lit(0))

    err = F.coalesce("errors", F.lit(""))
    past_mean = F.sum("amount").over(past) / F.col("k")
    loc_k = F.row_number().over(Window.partitionBy("card_id", "loc").orderBy("tsec", "row_id")) - 1
    out = d.select(
        "row_id", "user", "card", "ts", F.col("is_fraud").cast("int").alias("is_fraud"),
        hh.alias("hour"),
        ((F.dayofweek("ts") + 5) % 7).alias("dow"),
        (hh < 6).cast("int").alias("night"),
        F.col("amount"),
        (F.signum("amount") * F.log1p(F.abs("amount"))).alias("log_amount"),
        (F.col("amount") < 0).cast("int").alias("refund"),
        *[err.contains(lbl).cast("int").alias(c) for c, lbl in ERROR_TYPES.items()],
        (err != "").cast("int").alias("err_any"),
        F.when(F.col("k") > 0, (F.col("tsec") - F.lag("tsec").over(w)).cast("double")).otherwise(-1.0).alias("secs_prev"),
        F.when((F.col("k") > 0) & (past_mean > 0), F.col("amount") / past_mean).otherwise(-1.0).alias("amt_ratio"),
        F.row_number().over(Window.partitionBy("card_id", "day_n").orderBy("tsec", "row_id")).alias("rank_day"),
        (F.row_number().over(Window.partitionBy("card_id", "merchant_name").orderBy("tsec", "row_id")) == 1)
        .cast("int").alias("new_merchant"),
        (loc_k == 0).cast("int").alias("new_loc"),
        "online", "foreign",
        F.when(F.col("k") > 0, loc_k / F.col("k")).otherwise(-1.0).alias("share_loc"),
        F.when(F.col("k") > 0, F.sum("foreign").over(past) / F.col("k")).otherwise(-1.0).alias("share_abroad"),
        (F.col("k") - older(3600)).alias("n_1h"),
        (F.col("k") - older(86400)).alias("n_24h"),
        "mcc",
        F.date_format("ts", "yyyy-MM").alias("ym"),
    )
    return out.join(F.broadcast(mcc_df), "mcc", "left").fillna({"mcc_idx": len(mcc_map)})


def main():
    spark = get_spark(app="features")
    t0 = time.time()
    df = spark.read.parquet(str(ROOT / "data/interim/transactions.parquet"))
    out = compute_features_spark(spark, df)
    out.write.mode("overwrite").parquet(str(ROOT / "data/features/features_spark.parquet"))
    secs = round(time.time() - t0, 1)
    n = spark.read.parquet(str(ROOT / "data/features/features_spark.parquet")).count()
    timing = {"features_plus_write_s": secs, "rows": n, "cores": spark.sparkContext.defaultParallelism}
    (ROOT / "results/features_timing_spark.json").write_text(json.dumps(timing, indent=2))
    print(timing)
    spark.stop()


if __name__ == "__main__":
    main()
