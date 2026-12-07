import json
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd

from mlops_longterm_stock_prediction.features.build import FEATURES
from mlops_longterm_stock_prediction.model.dataset import (
    excess_return_labels,
    split_by_time,
)

log = logging.getLogger("drift-monitor")

QUANTILE_COLUMNS = ["q0.1", "q0.25", "q0.5", "q0.75", "q0.9"]
REFERENCE_ROWS = 5000
SEED = 42


def monitoring_sets(
    features: pd.DataFrame,
    prices: pd.DataFrame,
    config: dict,
    rows: int = REFERENCE_ROWS,
    seed: int = SEED,
) -> dict[str, pd.DataFrame]:
    """The reference sample, the replay set and the label store, built with the
    training code's labels and purged split. Replay rows come from both held-out
    periods (column `period`): the test period drifts against the training years,
    so the threshold calibration may need the validation period as its clean set."""
    features = features[features["feature_version"] == config["feature_version"]]
    features = features.assign(date=naive_dates(features["date"]))
    labels = excess_return_labels(
        prices.assign(date=naive_dates(prices["date"])),
        config["horizon_days"],
        features["ticker"].unique(),
    )
    data = features.merge(labels, on=["ticker", "date"], how="inner")
    splits = split_by_time(data, config["split"])

    train = splits["train"]
    reference = train.sample(n=min(rows, len(train)), random_state=seed)
    held_out = (
        pd.concat(
            [splits[p].assign(period=p) for p in ("validation", "test")],
            ignore_index=True,
        )
        .rename(columns={"date": "as_of"})
        .sort_values(["as_of", "ticker"])
        .reset_index(drop=True)
    )
    return {
        "reference": reference.rename(columns={"date": "as_of"})[
            ["ticker", "as_of", *FEATURES]
        ]
        .sort_values(["as_of", "ticker"])
        .reset_index(drop=True),
        "replay": held_out[
            ["ticker", "as_of", "period", *FEATURES, "label", "label_end"]
        ],
        "labels": held_out[["ticker", "as_of", "label", "label_end"]],
    }


def naive_dates(dates: pd.Series) -> pd.Series:
    """Delta returns `date` columns as UTC timestamps or plain dates; merge keys
    must agree."""
    dates = pd.to_datetime(dates)
    if dates.dt.tz is not None:
        dates = dates.dt.tz_convert(None)
    return dates.astype("datetime64[ns]")


def reference_metadata(
    sets: dict[str, pd.DataFrame], config: dict, model: dict, seed: int = SEED
) -> dict:
    """`model` carries the UC name, version and its data lineage tags."""
    return {
        **model,
        "feature_version": config["feature_version"],
        "train_start": config["split"]["train_start"],
        "train_end": config["split"]["train_end"],
        "test_start": config["split"]["test_start"],
        "test_end": config["split"]["test_end"],
        "seed": seed,
        "reference_rows": len(sets["reference"]),
        "replay_rows": len(sets["replay"]),
        "label_rows": len(sets["labels"]),
        "exported_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def log_file(log_dir: Path, when: datetime) -> Path:
    return Path(log_dir) / f"{when:%Y-%m-%d}.jsonl"


def read_window(log_dir: Path, start: datetime, end: datetime) -> pd.DataFrame:
    """Request-log records with start < time <= end. The window may span midnight,
    so every daily file it touches is read."""
    paths, day = [], start.date()
    while day <= end.date():
        paths.append(Path(log_dir) / f"{day:%Y-%m-%d}.jsonl")
        day += timedelta(days=1)
    records = []
    for path in paths:
        if path.exists():
            with path.open() as handle:
                records.extend(parse_lines(handle))
    if not records:
        return pd.DataFrame(columns=["time", "request_id", "ticker", "as_of"])
    frame = pd.DataFrame.from_records(records)
    frame["time"] = pd.to_datetime(frame["time"], utc=True)
    # A feature that is null in every record would otherwise load as object.
    numeric = [
        c for c in [*FEATURES, *QUANTILE_COLUMNS] if c in frame and c != "sector"
    ]
    frame[numeric] = frame[numeric].apply(pd.to_numeric, errors="coerce")
    return select_window(frame, start, end)


def parse_lines(lines) -> list[dict]:
    """Complete JSON lines only: the service may be appending while the job reads,
    and a torn line (half a write, or a full disk) must not stop every later run."""
    records, skipped = [], 0
    for line in lines:
        if not line.endswith("\n"):
            skipped += 1
            continue
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            skipped += 1
    if skipped:
        log.warning("skipped %d incomplete or invalid request-log lines", skipped)
    return records


def select_window(frame: pd.DataFrame, start: datetime, end: datetime) -> pd.DataFrame:
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    inside = (frame["time"] > start) & (frame["time"] <= end)
    return frame[inside].reset_index(drop=True)


def attach_labels(
    window: pd.DataFrame, labels: pd.DataFrame, now: datetime
) -> pd.DataFrame:
    """Window rows whose label has matured by `now`, with the label."""
    if window.empty:
        return window.assign(label=pd.Series(dtype=float))
    keys = window.assign(as_of=pd.to_datetime(window["as_of"]))
    store = labels.assign(
        as_of=pd.to_datetime(labels["as_of"]),
        label_end=pd.to_datetime(labels["label_end"]),
    )
    joined = keys.merge(store, on=["ticker", "as_of"], how="inner")
    matured = joined["label_end"] < pd.Timestamp(now).tz_localize(None)
    return joined[matured & joined["label"].notna()].reset_index(drop=True)


def shift_rows(
    rows: pd.DataFrame, feature: str, factor: float, fraction: float, seed: int
) -> tuple[pd.DataFrame, pd.Index]:
    """Multiplies `feature` by `factor` in a seeded `fraction` of the rows; returns
    the shifted copy and the index of the changed rows."""
    chosen = rows.sample(frac=fraction, random_state=seed).index
    shifted = rows.copy()
    shifted.loc[chosen, feature] = shifted.loc[chosen, feature] * factor
    return shifted, chosen
