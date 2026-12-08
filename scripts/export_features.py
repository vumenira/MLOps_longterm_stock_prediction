"""One-off export of the latest gold.features row per ticker to .cache/agent/,
read by the agent's get_features tool (never committed: Yahoo terms)."""

import argparse
import json
import math
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from databricks.sdk import WorkspaceClient

from mlops_longterm_stock_prediction.features.build import FEATURE_VERSION, FEATURES
from mlops_longterm_stock_prediction.rag.index import DEFAULT_CATALOG, dev_schema
from scripts.export_monitoring import query

LATEST = """
SELECT ticker, date, {columns} FROM {table} VERSION AS OF {version}
WHERE feature_version = '{feature_version}'
QUALIFY row_number() OVER (PARTITION BY ticker ORDER BY date DESC) = 1
"""


def latest_rows(features: pd.DataFrame) -> pd.DataFrame:
    frame = features.assign(date=pd.to_datetime(features["date"]))
    latest = frame.sort_values("date").groupby("ticker", as_index=False).tail(1)
    latest = latest.sort_values("ticker").reset_index(drop=True)
    latest["as_of"] = latest["date"].dt.strftime("%Y-%m-%d")
    return latest[["ticker", "as_of", *FEATURES]]


def snapshot_metadata(latest: pd.DataFrame, table: str, version: int) -> dict:
    return {
        "exported_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "data_version": f"{table}@v{version}",
        "feature_version": FEATURE_VERSION,
        "n_tickers": len(latest),
        "max_as_of": latest["as_of"].max(),
    }


def row_features(row: pd.Series) -> dict:
    values = {}
    for name in FEATURES:
        value = row[name]
        if value is None or (isinstance(value, float) and math.isnan(value)):
            values[name] = None
        elif name == "sector":
            values[name] = str(value)
        else:
            values[name] = float(value)
    return values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=".cache/agent")
    args = parser.parse_args()

    workspace = WorkspaceClient()
    warehouse = next(iter(workspace.warehouses.list())).id
    table = f"{DEFAULT_CATALOG}.{dev_schema(workspace, 'gold')}.features"
    version = int(
        query(workspace, warehouse, f"DESCRIBE HISTORY {table} LIMIT 1")[
            "version"
        ].iloc[0]
    )
    features = query(
        workspace,
        warehouse,
        LATEST.format(
            columns=", ".join(FEATURES),
            table=table,
            version=version,
            feature_version=FEATURE_VERSION,
        ),
    )
    latest = latest_rows(features)
    metadata = snapshot_metadata(latest, table, version)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    latest.to_parquet(out / "features.parquet", index=False)
    (out / "features.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(
        f"{metadata['n_tickers']} tickers, latest as_of {metadata['max_as_of']}, "
        f"{metadata['data_version']} -> {out / 'features.parquet'}"
    )


if __name__ == "__main__":
    main()
