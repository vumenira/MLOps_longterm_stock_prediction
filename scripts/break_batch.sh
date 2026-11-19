#!/usr/bin/env bash
# Demo of the quality gate: corrupt one already-extracted bronze batch, then rerun
# the job without `extract` so the corrupted file is what flows into the pipeline.
# A full rerun of the job afterwards restores the batch from the source.
set -euo pipefail

BATCH_START=${1:-2026-11-01}
BATCH_END=${2:-2026-11-19}

JOB_ID=$(databricks bundle summary -o json | python3 -c "import sys,json; print(json.load(sys.stdin)['resources']['jobs']['ingest']['id'])")
RAW=$(databricks bundle summary -o json | python3 -c "
import sys, json
r = json.load(sys.stdin)['resources']
print('/Volumes/{}/{}/{}'.format(r['volumes']['raw']['catalog_name'], r['schemas']['bronze']['name'], r['volumes']['raw']['name']))")
REMOTE="dbfs:${RAW}/prices/batch_start=${BATCH_START}/prices.parquet"
LOCAL=$(mktemp -d)/prices.parquet

databricks fs cp "$REMOTE" "$LOCAL" --overwrite
uv run python - "$LOCAL" <<'PY'
import sys
import pandas as pd

path = sys.argv[1]
prices = pd.read_parquet(path)
day = sorted(prices["date"].unique())[len(prices["date"].unique()) // 2]
broken = (prices["ticker"] == "AAPL") & (prices["date"] == day)
prices.loc[broken, ["open", "high", "low", "close", "adj_close"]] *= 10
prices.to_parquet(path, index=False)
print(f"corrupted: AAPL prices x10 on {pd.Timestamp(day).date()}")
PY
databricks fs cp "$LOCAL" "$REMOTE" --overwrite

databricks jobs run-now --json "{
  \"job_id\": $JOB_ID,
  \"job_parameters\": {\"batch_start\": \"$BATCH_START\", \"batch_end\": \"$BATCH_END\"},
  \"only\": [\"validate\", \"transform\", \"quality_check\", \"load\", \"build_features\"]
}" || true
