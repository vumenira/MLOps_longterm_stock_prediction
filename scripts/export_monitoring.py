"""One-off export of the monitoring reference, replay set and label store from
Databricks to .cache/monitoring/ (never committed: Yahoo terms)."""

import argparse
import io
import json
import time
from pathlib import Path

import mlflow
import pandas as pd
import pyarrow as pa
import requests
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.sql import Disposition, Format, StatementState

from mlops_longterm_stock_prediction.model.config import load_config
from mlops_longterm_stock_prediction.monitoring.windows import (
    REFERENCE_ROWS,
    SEED,
    monitoring_sets,
    reference_metadata,
)
from scripts.model_info import model_name

DONE = {StatementState.SUCCEEDED, StatementState.FAILED, StatementState.CANCELED}


def parse_data_version(tag: str) -> dict[str, tuple[str, int]]:
    """'cat.gold.features@v10;cat.silver.prices@v14' -> {'features': (table, 10), ...}"""
    tables = {}
    for part in tag.split(";"):
        table, version = part.split("@v")
        tables[table.rsplit(".", 1)[1]] = (table, int(version))
    return tables


def query(workspace: WorkspaceClient, warehouse: str, statement: str) -> pd.DataFrame:
    # Inline results stop at 25 MiB; the features export is larger, so Arrow
    # chunks are downloaded from presigned links (sent without the token).
    response = workspace.statement_execution.execute_statement(
        statement=statement,
        warehouse_id=warehouse,
        wait_timeout="50s",
        disposition=Disposition.EXTERNAL_LINKS,
        format=Format.ARROW_STREAM,
    )
    while response.status.state not in DONE:
        time.sleep(5)
        response = workspace.statement_execution.get_statement(response.statement_id)
    if response.status.state != StatementState.SUCCEEDED:
        raise RuntimeError(f"{statement}\n-> {response.status.error}")
    tables = []
    for index in range(response.manifest.total_chunk_count or 0):
        chunk = workspace.statement_execution.get_statement_result_chunk_n(
            response.statement_id, index
        )
        for link in chunk.external_links or []:
            body = requests.get(link.external_link, timeout=300)
            body.raise_for_status()
            tables.append(pa.ipc.open_stream(io.BytesIO(body.content)).read_all())
    if not tables:
        return pd.DataFrame()
    return pa.concat_tables(tables).to_pandas()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--alias", default="champion")
    parser.add_argument("--rows", type=int, default=REFERENCE_ROWS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", default=".cache/monitoring")
    args = parser.parse_args()

    config = load_config()
    mlflow.set_registry_uri("databricks-uc")
    name = model_name()
    version = mlflow.MlflowClient().get_model_version_by_alias(name, args.alias)
    tables = parse_data_version(version.tags["data_version"])
    (features_table, features_version) = tables["features"]
    (prices_table, prices_version) = tables["prices"]
    split = config["split"]
    # Labels need prices up to horizon_days after the last test row (~9 months).
    prices_end = pd.Timestamp(split["test_end"]) + pd.DateOffset(months=9)

    workspace = WorkspaceClient()
    warehouse = next(iter(workspace.warehouses.list())).id
    started = time.perf_counter()
    features = query(
        workspace,
        warehouse,
        f"SELECT * FROM {features_table} VERSION AS OF {features_version} "
        f"WHERE feature_version = '{config['feature_version']}' "
        f"AND date BETWEEN '{split['train_start']}' AND '{split['test_end']}'",
    )
    prices = query(
        workspace,
        warehouse,
        f"SELECT ticker, date, adj_close FROM {prices_table} "
        f"VERSION AS OF {prices_version} "
        f"WHERE date BETWEEN '{split['train_start']}' AND '{prices_end:%Y-%m-%d}'",
    )
    print(
        f"fetched {len(features)} feature rows ({features_table}@v{features_version})"
        f" and {len(prices)} price rows ({prices_table}@v{prices_version})"
        f" in {time.perf_counter() - started:.0f}s"
    )

    sets = monitoring_sets(features, prices, config, args.rows, args.seed)
    model = {
        "uc_model_name": name,
        "uc_version": version.version,
        "data_version": version.tags["data_version"],
        "features_table": features_table,
        "features_table_version": features_version,
        "prices_table": prices_table,
        "prices_table_version": prices_version,
    }
    metadata = reference_metadata(sets, config, model, args.seed)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for key, frame in sets.items():
        frame.to_parquet(out / f"{key}.parquet", index=False)
    (out / "reference.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
