import argparse

import pandas as pd
from delta.tables import DeltaTable
from pyspark.sql import SparkSession

from mlops_longterm_stock_prediction.pipeline.layout import staging_dir

RETENTION = """TBLPROPERTIES (
  'delta.deletedFileRetentionDuration' = 'interval 365 days',
  'delta.logRetentionDuration' = 'interval 365 days'
)"""

PRICES_DDL = """
CREATE TABLE IF NOT EXISTS {table} (
  ticker STRING, date DATE, open DOUBLE, high DOUBLE, low DOUBLE,
  close DOUBLE, adj_close DOUBLE, volume BIGINT
) {retention}"""

FUNDAMENTALS_DDL = """
CREATE TABLE IF NOT EXISTS {table} (
  ticker STRING, metric STRING, tag STRING, period STRING,
  period_start DATE, period_end DATE, value DOUBLE,
  form STRING, filed DATE, accn STRING
) {retention}"""

# Rerun-safe: a batch replaces its own rows, never adds duplicates.
PRICES_KEY = "t.ticker = s.ticker AND t.date = s.date"

# A later batch may refile a period; keep the earliest filing (point in time).
FUNDAMENTALS_KEY = (
    "t.ticker = s.ticker AND t.tag = s.tag AND t.period_end = s.period_end"
    " AND t.period_start <=> s.period_start"
)
FUNDAMENTALS_UPDATE_IF = "s.filed < t.filed OR (s.filed = t.filed AND s.accn <= t.accn)"


def load(spark, path, table, ddl, key, update_if, date_columns):
    spark.sql(ddl.format(table=table, retention=RETENTION))
    frame = pd.read_parquet(path)
    for column in date_columns:
        frame[column] = pd.to_datetime(frame[column]).dt.date
    target = spark.table(table)
    batch = spark.createDataFrame(frame[target.columns], schema=target.schema)

    (
        DeltaTable.forName(spark, table)
        .alias("t")
        .merge(batch.alias("s"), key)
        .whenMatchedUpdateAll(condition=update_if)
        .whenNotMatchedInsertAll()
        .execute()
    )
    print(f"{table}: batch {len(frame)} rows, table {spark.table(table).count()} rows")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", required=True)
    parser.add_argument("--batch-start", required=True)
    parser.add_argument("--silver", required=True)
    args = parser.parse_args()

    spark = SparkSession.builder.getOrCreate()
    stage = lambda source: staging_dir(args.raw_dir, source, args.batch_start)

    load(
        spark,
        stage("prices"),
        f"{args.silver}.prices",
        PRICES_DDL,
        PRICES_KEY,
        None,
        ["date"],
    )
    load(
        spark,
        stage("fundamentals"),
        f"{args.silver}.fundamentals",
        FUNDAMENTALS_DDL,
        FUNDAMENTALS_KEY,
        FUNDAMENTALS_UPDATE_IF,
        ["period_start", "period_end", "filed"],
    )


if __name__ == "__main__":
    main()
