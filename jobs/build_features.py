import argparse

from pyspark.sql import SparkSession

from mlops_longterm_stock_prediction.features.build import (
    FEATURE_VERSION,
    build_features,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--silver", required=True)
    parser.add_argument("--gold", required=True)
    args = parser.parse_args()

    spark = SparkSession.builder.getOrCreate()
    prices = spark.table(f"{args.silver}.prices").toPandas()
    fundamentals = spark.table(f"{args.silver}.fundamentals").toPandas()

    features = build_features(prices, fundamentals)

    table = f"{args.gold}.features"
    # Features use rolling windows over the whole history, so a run rebuilds its
    # whole feature_version instead of one batch; reruns give the same table.
    (
        spark.createDataFrame(features)
        .write.format("delta")
        .mode("overwrite")
        .option("replaceWhere", f"feature_version = '{FEATURE_VERSION}'")
        .option("mergeSchema", "true")
        .saveAsTable(table)
    )
    spark.sql(
        f"ALTER TABLE {table} SET TBLPROPERTIES ("
        "'delta.deletedFileRetentionDuration' = 'interval 365 days', "
        "'delta.logRetentionDuration' = 'interval 365 days')"
    )
    print(f"{table}: {len(features)} rows, version {FEATURE_VERSION}")


if __name__ == "__main__":
    main()
