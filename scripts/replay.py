"""Sends held-out rows to /predict: a clean batch, or one with an injected shift
(default: ret_12m x 1.5 in a seeded 30% of rows). The sent rows and the shifted
flags are kept in .cache/monitoring/replay_<batch>_<time>.parquet as the record
of the injection; the request log itself is never edited."""

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import requests

from mlops_longterm_stock_prediction.monitoring.replay import (
    prepare_batch,
    request_bodies,
)


def wait_for_tick(window_minutes: int, needed_seconds: float) -> None:
    """A batch that straddles a tick is split between two windows, and neither may
    reach the calibrated size: start right after the tick instead."""
    period = window_minutes * 60
    left = period - time.time() % period
    if left < needed_seconds:
        print(f"waiting {left:.0f} s for the next {window_minutes}-minute tick")
        time.sleep(left + 2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", choices=["clean", "shifted"], required=True)
    parser.add_argument("--rows", type=int)
    parser.add_argument("--period", default="test")
    parser.add_argument("--feature", default="ret_12m")
    parser.add_argument("--factor", type=float, default=1.5)
    parser.add_argument("--fraction", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--url", default="http://localhost:18000")
    parser.add_argument("--data", default=".cache/monitoring")
    parser.add_argument("--calibration", default="eval/drift_calibration.json")
    parser.add_argument("--window-minutes", type=int, default=10)
    args = parser.parse_args()

    # The threshold is tied to the calibrated window size, so a batch fills one.
    rows = args.rows or json.loads(Path(args.calibration).read_text())["chosen"]["rows"]
    data = Path(args.data)
    sent = prepare_batch(
        pd.read_parquet(data / "replay.parquet"),
        args.batch,
        rows,
        args.period,
        args.feature,
        args.factor,
        args.fraction,
        args.seed,
    )
    # About 0.1 s per request of 20 rows through the port-forward, with margin.
    wait_for_tick(args.window_minutes, needed_seconds=30 + rows / 20 * 0.3)
    started = datetime.now(UTC)
    statuses: dict[int, int] = {}
    with requests.Session() as session:
        for body in request_bodies(sent):
            response = session.post(f"{args.url}/predict", json=body, timeout=30)
            statuses[response.status_code] = statuses.get(response.status_code, 0) + 1
    record = data / f"replay_{args.batch}_{started:%Y%m%dT%H%M%S}.parquet"
    sent.to_parquet(record, index=False)
    print(
        json.dumps(
            {
                "batch": args.batch,
                "rows": len(sent),
                "shifted_rows": int(sent["shifted"].sum()),
                "shift": f"{args.feature} x {args.factor} in {args.fraction:.0%}"
                if args.batch == "shifted"
                else None,
                "started": started.isoformat(timespec="seconds"),
                "responses": statuses,
                "record": str(record),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
