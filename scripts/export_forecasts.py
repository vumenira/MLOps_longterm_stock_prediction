import argparse
import json
from pathlib import Path

import mlflow
import pandas as pd
from databricks.sdk import WorkspaceClient

from mlops_longterm_stock_prediction.features.build import FEATURES
from scripts.model_info import model_name

QUERY = """
SELECT * FROM {table}
WHERE feature_version = '{feature_version}' AND ticker IN ({tickers})
QUALIFY row_number() OVER (PARTITION BY ticker ORDER BY date DESC) = 1
"""


def latest_features(
    table: str, feature_version: str, tickers: list[str]
) -> pd.DataFrame:
    workspace = WorkspaceClient()
    warehouse = next(iter(workspace.warehouses.list())).id
    result = workspace.statement_execution.execute_statement(
        statement=QUERY.format(
            table=table,
            feature_version=feature_version,
            tickers=", ".join(f"'{t}'" for t in tickers),
        ),
        warehouse_id=warehouse,
        wait_timeout="50s",
    )
    columns = [c.name for c in result.manifest.schema.columns]
    frame = pd.DataFrame(result.result.data_array, columns=columns)
    for column in frame.columns.difference(
        ["ticker", "date", "sector", "feature_version"]
    ):
        frame[column] = pd.to_numeric(frame[column])
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tickers", default="JNJ,NVDA,JPM,KO")
    parser.add_argument("--alias", default="champion")
    parser.add_argument("--out", default="eval/forecast_examples.json")
    args = parser.parse_args()

    mlflow.set_tracking_uri("databricks")
    mlflow.set_registry_uri("databricks-uc")
    name = model_name()
    version = mlflow.MlflowClient().get_model_version_by_alias(name, args.alias)
    model = mlflow.pyfunc.load_model(f"models:/{name}@{args.alias}")
    feature_version = version.tags.get("feature_version") or "v2"
    gold = name.rsplit(".", 1)[0]

    features = latest_features(
        f"{gold}.features", feature_version, args.tickers.split(",")
    ).sort_values("ticker")
    quantiles = model.predict(features[FEATURES])
    examples = [
        {
            "ticker": row.ticker,
            "as_of": str(row.date)[:10],
            "model": name,
            "model_version": version.version,
            "alias": args.alias,
            "quantiles": {c: round(float(v), 4) for c, v in q.items()},
        }
        for row, (_, q) in zip(
            features.itertuples(index=False), quantiles.iterrows(), strict=True
        )
    ]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(examples, indent=2) + "\n")
    print(json.dumps(examples, indent=2))


if __name__ == "__main__":
    main()
