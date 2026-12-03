import argparse

import mlflow
from pyspark.sql import SparkSession

from mlops_longterm_stock_prediction.model.config import load_config
from mlops_longterm_stock_prediction.model.tracking import (
    flat_metrics,
    log_model_run,
    register,
)
from mlops_longterm_stock_prediction.model.train import (
    MODEL_KINDS,
    parse_kinds,
    train_and_evaluate,
)
from mlops_longterm_stock_prediction.universe import BENCHMARK


def latest_version(spark, table: str) -> int:
    return spark.sql(f"DESCRIBE HISTORY {table} LIMIT 1").first()["version"]


def read_version(spark, table: str, version: int):
    return spark.read.option("versionAsOf", version).table(table).toPandas()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", required=True)
    parser.add_argument("--silver", required=True)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--git-commit", required=True)
    parser.add_argument("--kinds", type=parse_kinds, default=MODEL_KINDS)
    args = parser.parse_args()

    spark = SparkSession.builder.getOrCreate()
    features_table, prices_table = f"{args.gold}.features", f"{args.silver}.prices"
    features_version = latest_version(spark, features_table)
    prices_version = latest_version(spark, prices_table)
    lineage = {
        "git_commit": args.git_commit,
        "benchmark": BENCHMARK,
        "data_version": f"{features_table}@v{features_version};{prices_table}@v{prices_version}",
        "features_table": features_table,
        "features_table_version": str(features_version),
        "prices_table": prices_table,
        "prices_table_version": str(prices_version),
    }

    features = read_version(spark, features_table, features_version)
    prices = read_version(spark, prices_table, prices_version)
    config = load_config()
    models, results, sizes, splits = train_and_evaluate(
        features, prices, config, kinds=args.kinds
    )

    mlflow.set_registry_uri("databricks-uc")
    mlflow.set_experiment(args.experiment)
    client = mlflow.MlflowClient()

    versions = {}
    for name, model in models.items():
        metrics = flat_metrics(results, name) | {
            f"rows_{k}": v for k, v in sizes.items()
        }
        run_id = log_model_run(name, model, config, metrics, lineage, splits["train"])
        versions[name] = register(
            run_id, args.model_name, lineage | {"model_kind": name}
        )
        print(
            f"{name}: run {run_id}, version {versions[name]}, "
            f"validation pinball {metrics['validation_pinball_mean']:.4f}, "
            f"test pinball {metrics['test_pinball_mean']:.4f}"
        )

    best = min(versions, key=lambda n: results[(n, "validation")]["pinball_mean"])
    client.set_registered_model_alias(args.model_name, "challenger", versions[best])
    print(f"alias challenger -> version {versions[best]} ({best})")


if __name__ == "__main__":
    main()
