from pyspark.sql import functions as F, Window

PRICES = ("open", "high", "low", "close", "volume")
KEY = ("source", "symbol", "bar_interval", "bar_date")
WEEKEND_SYMBOLS = ["AAPL", "MSFT", "NVDA"]

FINITE = " AND ".join(f"abs({n}) <= 1.7976931348623157E308D" for n in PRICES)
VALID = f"""
  {FINITE}
  AND open > 0 AND high > 0 AND low > 0 AND close > 0 AND volume >= 0
  AND high >= greatest(open, close, low)
  AND low <= least(open, close, high)
"""

def classify_bars(bars):
    is_yahoo_1d = (F.col("source") == "yahoo") & (F.col("bar_interval") == "1d")
    classified = bars.dropDuplicates().withColumn(
        "reject_reason",
        F.when(F.col("missing_record"), F.lit("missing_or_unparseable_record"))
         .when(~F.coalesce(F.expr("""
             raw_date = CAST(bar_date AS STRING)
             AND bar_date >= CAST(requested_from AS DATE)
             AND bar_date < CAST(requested_to_exclusive AS DATE)
         """), F.lit(False)), F.lit("invalid_session_date"))
         .when(~F.coalesce(F.expr(VALID), F.lit(False)), F.lit("invalid_ohlcv"))
         .when(is_yahoo_1d & F.col("symbol").isin(WEEKEND_SYMBOLS)
               & F.dayofweek("bar_date").isin(1, 7), F.lit("weekend_session"))
         .when(is_yahoo_1d & ((F.col("volume") % 1) != 0), F.lit("fractional_volume"))
    )
    return classified.withColumn(
        "valid_versions",
        F.sum(F.col("reject_reason").isNull().cast("int")).over(Window.partitionBy(*KEY)),
    ).withColumn(
        "reject_reason",
        F.when(F.col("reject_reason").isNull() & (F.col("valid_versions") > 1),
               F.lit("conflicting_bar_key")).otherwise(F.col("reject_reason")),
    )

def monthly_rollup_sql(source_table):
    return f"""
    WITH monthly AS (
      SELECT source, symbol, bar_interval, trunc(bar_date, 'MONTH') AS bar_month,
        min(bar_date) AS first_session, max(bar_date) AS last_session,
        count(*) AS observed_sessions,
        min_by(open, bar_date) AS first_open, max(high) AS period_high, min(low) AS period_low,
        min_by(close, bar_date) AS first_close, max_by(close, bar_date) AS last_close,
        sum(volume) AS total_volume
      FROM {source_table}
      GROUP BY source, symbol, bar_interval, trunc(bar_date, 'MONTH')
    )
    SELECT *, CASE WHEN observed_sessions > 1
      THEN 100.0 * (last_close / first_close - 1.0) END AS close_change_pct
    FROM monthly
    """