import argparse

import mlflow
from pyspark.sql import SparkSession

from mlops_longterm_stock_prediction.model.train import train_and_evaluate


class ReproductionFailed(Exception):
    pass


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--model-version", required=True)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--git-commit", required=True)
    parser.add_argument("--tolerance", type=float, required=True)
    args = parser.parse_args()

    mlflow.set_registry_uri("databricks-uc")
    client = mlflow.MlflowClient()
    version = client.get_model_version(args.model_name, args.model_version)
    run = client.get_run(version.run_id)
    tags = run.data.tags

    if tags["git_commit"] != args.git_commit:
        raise ReproductionFailed(
            f"deployed code is {args.git_commit}, the model was built by "
            f"{tags['git_commit']}: deploy that commit first (make reproduce does it)"
        )

    spark = SparkSession.builder.getOrCreate()
    read = lambda table, v: spark.read.option("versionAsOf", int(v)).table(table)
    features = read(tags["features_table"], tags["features_table_version"]).toPandas()
    prices = read(tags["prices_table"], tags["prices_table_version"]).toPandas()
    config = mlflow.artifacts.load_dict(f"runs:/{run.info.run_id}/train_config.yml")

    kind = tags["model_kind"]
    _, results, _, _ = train_and_evaluate(features, prices, config, kinds=(kind,))
    original = run.data.metrics["test_pinball_mean"]
    reproduced = results[(kind, "test")]["pinball_mean"]
    difference = abs(reproduced - original) / original

    mlflow.set_experiment(args.experiment)
    with mlflow.start_run(run_name=f"reproduce_v{args.model_version}"):
        mlflow.set_tags(
            {
                "reproduces_run_id": run.info.run_id,
                **{k: tags[k] for k in ("git_commit", "data_version", "model_kind")},
            }
        )
        mlflow.log_metrics(
            {
                "original_test_pinball_mean": original,
                "reproduced_test_pinball_mean": reproduced,
                "relative_difference": difference,
            }
        )

    print(
        f"version {args.model_version} ({kind}): original {original:.6f}, "
        f"reproduced {reproduced:.6f}, relative difference {difference:.2e}"
    )
    if difference > args.tolerance:
        raise ReproductionFailed(f"difference {difference:.2e} > {args.tolerance}")


if __name__ == "__main__":
    main()
