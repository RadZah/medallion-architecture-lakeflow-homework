# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Gold: build a monthly stock summary
# MAGIC Use the same catalog, schema, and prefix as Silver. This notebook rebuilds a managed
# MAGIC Delta table from all current Silver rows, with one row per source, ticker, interval, and month.

# COMMAND ----------

active_catalog, active_schema = spark.sql("SELECT current_catalog(), current_schema()").first()
for name, default in {
    "catalog": active_catalog,
    "schema": active_schema,
    "prefix": "stock_lab",
}.items():
    dbutils.widgets.text(name, default)

# COMMAND ----------

import re

catalog, schema, prefix = (dbutils.widgets.get(k).strip() for k in ("catalog", "schema", "prefix"))
if not all(re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]*", x) for x in (catalog, schema, prefix)):
    raise ValueError("Use letters, digits, underscores, or hyphens for catalog, schema, and prefix.")
if catalog.lower() in {"hive_metastore", "spark_catalog"}:
    raise ValueError("Set the catalog widget to the Unity Catalog catalog used in Silver.")

def table(suffix):
    return f"`{catalog}`.`{schema}`.`{prefix}_{suffix}`"

silver, gold = table("silver"), table("gold_monthly")
if not spark.catalog.tableExists(silver):
    raise ValueError(f"Run Silver first with these settings: {silver}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Aggregate the available sessions
# MAGIC `close_change_pct` compares the first and last available closes in each month. It is
# MAGIC null when only one session is available. Months can be partial, and the change
# MAGIC does not include dividends.

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE TABLE {gold} USING DELTA AS
WITH monthly AS (
  SELECT
    source, symbol, bar_interval, trunc(bar_date, 'MONTH') AS bar_month,
    min(bar_date) AS first_session, max(bar_date) AS last_session,
    count(*) AS observed_sessions,
    min_by(open, bar_date) AS first_open,
    max(high) AS period_high,
    min(low) AS period_low,
    min_by(close, bar_date) AS first_close,
    max_by(close, bar_date) AS last_close,
    sum(volume) AS total_volume
  FROM {silver}
  GROUP BY source, symbol, bar_interval, trunc(bar_date, 'MONTH')
)
SELECT *,
  CASE WHEN observed_sessions > 1
    THEN 100.0 * (last_close / first_close - 1.0)
  END AS close_change_pct
FROM monthly
""")

summary = spark.table(gold)
covered = summary.agg({"observed_sessions": "sum"}).first()[0] or 0
assert covered == spark.table(silver).count(), "Gold session counts do not reconcile to Silver."
print(f"Gold contains {summary.count()} monthly rows covering {covered} Silver bars.")
display(summary.orderBy("source", "symbol", "bar_month"))

# COMMAND ----------

# COMMAND ----------
# MAGIC %md
# MAGIC ## Daily SMA crossovers

# COMMAND ----------
from pyspark.sql import functions as F, Window

crossovers = table("gold_crossovers")

def compute_crossovers(daily_bars):
    series = ("source", "symbol", "bar_interval")
    w = Window.partitionBy(*series).orderBy("bar_date")
    w50, w200 = w.rowsBetween(-49, 0), w.rowsBetween(-199, 0)

    df = (daily_bars
        .withColumn("sma_50",  F.when(F.count("close").over(w50) == 50,   F.avg("close").over(w50)))
        .withColumn("sma_200", F.when(F.count("close").over(w200) == 200, F.avg("close").over(w200)))
        .withColumn("prev_50",  F.lag("sma_50").over(w))
        .withColumn("prev_200", F.lag("sma_200").over(w)))

    ready = (F.col("sma_50").isNotNull() & F.col("sma_200").isNotNull()
             & F.col("prev_50").isNotNull() & F.col("prev_200").isNotNull())

    signal = (F.when(ready & (F.col("prev_50") <= F.col("prev_200")) & (F.col("sma_50") > F.col("sma_200")),
                     F.lit("golden_cross"))
               .when(ready & (F.col("prev_50") >= F.col("prev_200")) & (F.col("sma_50") < F.col("sma_200")),
                     F.lit("death_cross")))

    return (df.withColumn("signal_type", signal)
              .where("signal_type IS NOT NULL")
              .select(*series, "bar_date", "sma_50", "sma_200", "signal_type"))

events = compute_crossovers(spark.table(silver))
events.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(crossovers)
display(spark.table(crossovers).orderBy("source", "symbol", "bar_date"))
