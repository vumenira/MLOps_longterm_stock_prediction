"""Measures the drift score of one feature on clean and shifted windows drawn
from held-out rows, with the same Evidently test as the drift job, and picks the
threshold and the window size.

The threshold is the clean windows' (1 - max false alarm) quantile, so at most
that share of clean windows alarms. The window is the smallest size whose
detection rate on shifted windows reaches --min-detection."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mlops_longterm_stock_prediction.monitoring.drift import NUM_METHOD, data_drift
from mlops_longterm_stock_prediction.monitoring.windows import shift_rows

QUANTILES = [0.05, 0.25, 0.5, 0.75, 0.95]


def scores(
    reference: pd.DataFrame,
    pool: pd.DataFrame,
    args: argparse.Namespace,
    rows: int,
    shifted: bool,
) -> list[float]:
    rng = np.random.default_rng([args.seed, rows, int(shifted)])
    values = []
    for _ in range(args.windows):
        window = pool.sample(n=rows, random_state=int(rng.integers(2**31)))
        if shifted:
            window, _ = shift_rows(
                window,
                args.feature,
                args.factor,
                args.fraction,
                int(rng.integers(2**31)),
            )
        metrics, _ = data_drift(reference, window)
        values.append(metrics[f"feature_score.{args.feature}"])
    return values


def measure(clean: list[float], shifted: list[float], max_false_alarm: float) -> dict:
    clean, shifted = np.asarray(clean), np.asarray(shifted)
    threshold = float(np.quantile(clean, 1 - max_false_alarm))
    return {
        "threshold": threshold,
        "false_alarm_rate": float(np.mean(clean > threshold)),
        "detection_rate": float(np.mean(shifted > threshold)),
        "score_quantiles": {
            "clean": dict(zip(map(str, QUANTILES), np.quantile(clean, QUANTILES))),
            "shifted": dict(zip(map(str, QUANTILES), np.quantile(shifted, QUANTILES))),
        },
        "scores": {"clean": clean.tolist(), "shifted": shifted.tolist()},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=".cache/monitoring")
    parser.add_argument("--period", choices=["test", "validation"], default="test")
    parser.add_argument("--windows", type=int, default=200)
    parser.add_argument("--rows", default="300,1000,2000")
    parser.add_argument("--feature", default="ret_12m")
    parser.add_argument("--factor", type=float, default=1.5)
    parser.add_argument("--fraction", type=float, default=0.3)
    parser.add_argument("--max-false-alarm", type=float, default=0.05)
    parser.add_argument("--min-detection", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="eval/drift_calibration.json")
    args = parser.parse_args()

    data = Path(args.data)
    reference = pd.read_parquet(data / "reference.parquet")
    replay = pd.read_parquet(data / "replay.parquet")
    pool = replay[replay["period"] == args.period].reset_index(drop=True)

    sizes = {}
    for rows in map(int, args.rows.split(",")):
        clean = scores(reference, pool, args, rows, shifted=False)
        shifted = scores(reference, pool, args, rows, shifted=True)
        sizes[rows] = result = measure(clean, shifted, args.max_false_alarm)
        print(
            f"{rows:>5} rows: threshold {result['threshold']:.4f}, "
            f"false alarm {result['false_alarm_rate']:.3f}, "
            f"detection {result['detection_rate']:.3f}",
            flush=True,
        )
    enough = [r for r, m in sizes.items() if m["detection_rate"] >= args.min_detection]
    chosen = min(enough) if enough else max(sizes)
    keys = ("threshold", "false_alarm_rate", "detection_rate")

    summary = {
        "feature": args.feature,
        "method": NUM_METHOD,
        "clean_period": args.period,
        "windows": args.windows,
        "shift": {"factor": args.factor, "fraction": args.fraction},
        "seed": args.seed,
        "reference_rows": len(reference),
        "pool_rows": len(pool),
        "max_false_alarm": args.max_false_alarm,
        "min_detection": args.min_detection,
        "chosen": {"rows": chosen, **{k: sizes[chosen][k] for k in keys}},
        "sizes": sizes,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2) + "\n")
    print("chosen:", json.dumps(summary["chosen"]))


if __name__ == "__main__":
    main()
