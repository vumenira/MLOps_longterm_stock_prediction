import json
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from mlops_longterm_stock_prediction.features.build import FEATURES
from mlops_longterm_stock_prediction.monitoring.windows import (
    attach_labels,
    monitoring_sets,
    parse_lines,
    read_window,
    reference_metadata,
)
from mlops_longterm_stock_prediction.universe import BENCHMARK

CONFIG = {
    "horizon_days": 20,
    "feature_version": "v2",
    "split": {
        "train_start": "2020-01-01",
        "train_end": "2020-12-31",
        "validation_start": "2021-01-01",
        "validation_end": "2021-03-31",
        "test_start": "2021-04-01",
        "test_end": "2022-03-01",
    },
}


@pytest.fixture
def panel(make_prices):
    rng = np.random.default_rng(0)
    paths = {
        t: 100 * np.cumprod(1 + rng.normal(0, 0.01, 600))
        for t in ["AAA", "BBB", BENCHMARK]
    }
    prices = make_prices(paths)
    rows = prices[prices["ticker"] != BENCHMARK][["ticker", "date"]]
    features = rows.assign(
        **{name: rng.normal(size=len(rows)) for name in FEATURES if name != "sector"},
        sector="Tech",
        feature_version="v2",
    )
    # Delta hands dates back as UTC timestamps.
    features["date"] = features["date"].dt.tz_localize("UTC")
    return features, prices


def test_reference_is_a_seeded_sample_of_purged_training_rows(panel):
    features, prices = panel
    first = monitoring_sets(features, prices, CONFIG, rows=50, seed=42)
    second = monitoring_sets(features, prices, CONFIG, rows=50, seed=42)

    reference = first["reference"]
    assert len(reference) == 50
    pd.testing.assert_frame_equal(reference, second["reference"])
    assert reference["as_of"].between("2020-01-01", "2020-12-31").all()
    assert list(reference.columns) == ["ticker", "as_of", *FEATURES]


def test_replay_rows_carry_the_training_label(panel, make_prices):
    features, prices = panel
    sets = monitoring_sets(features, prices, CONFIG, rows=50)
    replay = sets["replay"]

    test = replay[replay["period"] == "test"]
    validation = replay[replay["period"] == "validation"]
    assert test["as_of"].between("2021-04-01", "2022-03-01").all()
    assert validation["as_of"].between("2021-01-01", "2021-03-31").all()
    assert len(test) and len(validation)
    assert replay["label"].notna().all()
    row = test.iloc[0]
    by_ticker = prices.set_index(["ticker", "date"])["adj_close"]
    dates = prices.loc[prices["ticker"] == row["ticker"], "date"].reset_index(drop=True)
    end = dates[dates.searchsorted(row["as_of"]) + CONFIG["horizon_days"]]
    stock = by_ticker[(row["ticker"], end)] / by_ticker[(row["ticker"], row["as_of"])]
    spy = by_ticker[(BENCHMARK, end)] / by_ticker[(BENCHMARK, row["as_of"])]
    assert row["label"] == pytest.approx(stock - spy)
    assert row["label_end"] == end
    pd.testing.assert_frame_equal(
        sets["labels"], replay[["ticker", "as_of", "label", "label_end"]]
    )


def test_metadata_names_versions_period_seed_and_rows(panel):
    features, prices = panel
    sets = monitoring_sets(features, prices, CONFIG, rows=50, seed=7)
    model = {"uc_version": "9", "features_table_version": 10}
    meta = reference_metadata(sets, CONFIG, model, seed=7)

    assert meta["uc_version"] == "9" and meta["features_table_version"] == 10
    assert (meta["train_start"], meta["train_end"]) == ("2020-01-01", "2020-12-31")
    assert (meta["seed"], meta["reference_rows"]) == (7, 50)
    assert meta["replay_rows"] == len(sets["replay"])
    json.dumps(meta)


def write_log(directory, records):
    for record in records:
        day = record["time"][:10]
        with (directory / f"{day}.jsonl").open("a") as handle:
            handle.write(json.dumps(record) + "\n")


def test_window_is_exclusive_at_start_and_inclusive_at_end(tmp_path):
    times = [
        "2026-12-07T12:00:00+00:00",
        "2026-12-07T12:00:01+00:00",
        "2026-12-07T12:10:00+00:00",
        "2026-12-07T12:10:01+00:00",
    ]
    write_log(
        tmp_path, [{"time": t, "ticker": "AAA", "as_of": "2024-01-02"} for t in times]
    )

    window = read_window(
        tmp_path,
        datetime(2026, 12, 7, 12, 0, tzinfo=UTC),
        datetime(2026, 12, 7, 12, 10, tzinfo=UTC),
    )

    assert [t.isoformat() for t in window["time"]] == [times[1], times[2]]


def test_window_spanning_midnight_reads_both_files(tmp_path):
    times = ["2026-12-06T23:55:00+00:00", "2026-12-07T00:02:00+00:00"]
    write_log(
        tmp_path, [{"time": t, "ticker": "AAA", "as_of": "2024-01-02"} for t in times]
    )

    window = read_window(
        tmp_path,
        datetime(2026, 12, 6, 23, 52, tzinfo=UTC),
        datetime(2026, 12, 7, 0, 2, tzinfo=UTC),
    )

    assert len(window) == 2


def test_empty_log_gives_an_empty_window(tmp_path):
    start = datetime(2026, 12, 7, 12, 0, tzinfo=UTC)
    assert read_window(tmp_path, start, start).empty


def test_only_matured_labels_are_attached():
    window = pd.DataFrame(
        {
            "ticker": ["AAA", "AAA", "BBB"],
            "as_of": ["2024-01-02", "2024-06-03", "2024-01-02"],
        }
    )
    labels = pd.DataFrame(
        {
            "ticker": ["AAA", "AAA"],
            "as_of": pd.to_datetime(["2024-01-02", "2024-06-03"]),
            "label": [0.1, 0.2],
            "label_end": pd.to_datetime(["2024-07-01", "2024-12-02"]),
        }
    )

    labeled = attach_labels(window, labels, datetime(2024, 10, 1, tzinfo=UTC))

    assert labeled["label"].tolist() == [0.1]


def test_a_torn_or_invalid_line_is_skipped():
    lines = ['{"a": 1}\n', "not json\n", "\n", '{"a": 2}\n', '{"a": 3, "b"']
    assert parse_lines(lines) == [{"a": 1}, {"a": 2}]
