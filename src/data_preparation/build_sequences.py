"""
Big-Data step for the deep-learning pipeline (Apache Spark).

raw readings (Parquet, local or hdfs://)  ->  de-duplicate -> drop sensor glitches -> impute gaps
  -> peer median per (state, category, day)  ->  8 channels per meter-day  ->  tensor (meters, 8, 365)

  python build_sequences.py --raw data/main/readings_raw.parquet --meters data/main/meters.csv --out data/main/sequences.npz
"""
import argparse, json, sys, time, tempfile, shutil
from pathlib import Path
import numpy as np
import pandas as pd
from pyspark.sql import SparkSession, functions as F, Window as W

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import BASELINE_DAYS, CHANNELS, SEQ_LEN

ap = argparse.ArgumentParser()
ap.add_argument("--raw", required=True)
ap.add_argument("--meters", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
t0 = time.time()

sp = (SparkSession.builder.appName("GridPulse-DL-sequences").master("local[4]")
      .config("spark.driver.memory", "3g").config("spark.sql.shuffle.partitions", "24")
      .config("spark.ui.showConsoleProgress", "false").getOrCreate())
sp.sparkContext.setLogLevel("ERROR")

raw = sp.read.parquet(a.raw)
report = {"raw_rows": raw.count()}
w = W.partitionBy("meter_id", "reading_date").orderBy("reading_id")
df = raw.withColumn("rn", F.row_number().over(w)).filter("rn = 1").drop("rn")
report["duplicates_removed"] = report["raw_rows"] - df.count()

# sensor glitches (negative, or > 15x the meter's own median) -> missing
med = df.groupBy("meter_id").agg(F.expr("percentile_approx(kwh, 0.5)").alias("med"))
df = df.join(med, "meter_id")
bad = (F.col("kwh") < 0) | (F.col("kwh") > 15 * F.col("med"))
report["glitches_nulled"] = df.filter(bad).count()
df = df.withColumn("kwh", F.when(bad, None).otherwise(F.col("kwh")))

# impute = mean of previous and next valid day
wp = W.partitionBy("meter_id").orderBy("reading_date")
prev_v = F.last("kwh", ignorenulls=True).over(wp.rowsBetween(W.unboundedPreceding, -1))
next_v = F.first("kwh", ignorenulls=True).over(wp.rowsBetween(1, W.unboundedFollowing))
share = F.col("peak_kwh") / (F.col("peak_kwh") + F.col("offpeak_kwh"))
df = (df.withColumn("reading_missing", F.col("kwh").isNull().cast("int"))
        .withColumn("peak_share", share)
        .withColumn("kwh", F.coalesce("kwh", (prev_v + next_v) / 2, prev_v, next_v)))
report["imputed_rows"] = df.filter("reading_missing = 1").count()

meters = sp.read.csv(a.meters, header=True, inferSchema=True).select("meter_id", "state", "category")
df = df.join(F.broadcast(meters), "meter_id")
peer = df.groupBy("state", "category", "reading_date").agg(F.expr("percentile_approx(kwh, 0.5)").alias("peer_kwh"))
df = df.join(F.broadcast(peer), ["state", "category", "reading_date"])

tmp = tempfile.mkdtemp()
(df.select("meter_id", "reading_date", "kwh", "peer_kwh", "peak_share", "tamper_event", "reading_missing", "power_factor")
   .write.mode("overwrite").parquet(tmp))
sp.stop()

# ---- long table -> (meters, days) matrices
pdf = pd.read_parquet(tmp)
shutil.rmtree(tmp)
pdf = pdf.sort_values(["meter_id", "reading_date"], ignore_index=True)
n = len(pdf) // SEQ_LEN
assert len(pdf) == n * SEQ_LEN, "every meter must have exactly 365 days"
M = lambda c: pdf[c].to_numpy(dtype=np.float32).reshape(n, SEQ_LEN)
kwh, peer_kwh, tamper, missing = M("kwh"), M("peer_kwh"), M("tamper_event"), M("reading_missing")
share, pfac = M("peak_share"), M("power_factor")
share = np.where(np.isnan(share), np.nanmedian(share, axis=1, keepdims=True), share)
dates = pd.to_datetime(pdf["reading_date"].iloc[:SEQ_LEN])
meter_ids = pdf["meter_id"].to_numpy()[::SEQ_LEN].astype(str)

base = lambda x: np.median(x[:, :BASELINE_DAYS], axis=1, keepdims=True)
own = np.log((kwh + 0.1) / (base(kwh) + 0.1))
rel = np.log((kwh + 0.1) / (peer_kwh + 0.1))
weekend = np.tile((dates.dt.dayofweek >= 5).to_numpy(np.float32), (n, 1))
X = np.stack([np.clip(own, -4, 3), np.clip(rel - base(rel), -4, 3), np.clip(rel, -5, 5) / 2.5,
              np.clip((share - base(share)) * 5, -3, 3), tamper, missing,
              np.clip((pfac - base(pfac)) * 10, -3, 3), weekend], axis=1).astype(np.float32)
assert X.shape == (n, len(CHANNELS), SEQ_LEN) and np.isfinite(X).all()

md = pd.read_csv(a.meters, keep_default_na=False).set_index("meter_id").loc[meter_ids]
onset = np.array([(pd.Timestamp(d) - dates.iloc[0]).days if d else -1 for d in md["theft_start_date"]])
np.savez_compressed(a.out, X=X, y=md["label_theft"].to_numpy(np.int64), kwh=kwh.astype(np.float16), meter_id=meter_ids,
                    state=md["state"].to_numpy(str), discom=md["discom"].to_numpy(str), category=md["category"].to_numpy(str),
                    theft_type=md["theft_type"].to_numpy(str), confuser=md["legit_confuser"].to_numpy(str), onset=onset,
                    dates=dates.dt.strftime("%Y-%m-%d").to_numpy(str))
report.update(meters=n, days=SEQ_LEN, channels=len(CHANNELS), theft_meters=int(md["label_theft"].sum()),
              spark_seconds=round(time.time() - t0, 1))
Path(a.out).with_suffix(".json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
