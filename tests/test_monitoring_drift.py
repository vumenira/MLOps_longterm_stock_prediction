from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("evidently")

from mlops_longterm_stock_prediction.features.build import FEATURES
from mlops_longterm_stock_prediction.monitoring.drift import (
    MIN_ROWS,
    NUMERIC,
    compute,
    data_drift,
    quality,
    window_bounds,
)


def frame(rows: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = pd.DataFrame({name: rng.normal(size=rows) for name in NUMERIC})
    data["sector"] = rng.choice(["Tech", "Energy", "Health Care"], rows)
    quantiles = np.sort(rng.normal(size=(rows, 5)), axis=1)
    for i, q in enumerate(["q0.1", "q0.25", "q0.5", "q0.75", "q0.9"]):
        data[q] = quantiles[:, i]
    return data


def test_window_bounds_end_at_the_job_start():
    start, end = window_bounds(datetime(2026, 12, 7, 12, 10, tzinfo=UTC), 10)
    assert (start.hour, start.minute, end.minute) == (12, 0, 10)


def test_a_late_start_reads_the_window_of_its_tick():
    late = datetime(2026, 12, 7, 12, 14, 37, 120, tzinfo=UTC)
    start, end = window_bounds(late, 10)
    assert (start, end) == (
        datetime(2026, 12, 7, 12, 0, tzinfo=UTC),
        datetime(2026, 12, 7, 12, 10, tzinfo=UTC),
    )


def test_scaled_column_is_detected_and_an_unchanged_one_is_not():
    reference, current = frame(5000, 1), frame(300, 2)
    current["ret_12m"] = current["ret_12m"] * 3 + 1

    metrics, _ = data_drift(reference, current)

    assert metrics["feature_score.ret_12m"] > 0.5
    assert metrics["feature_detected.ret_12m"] == 1.0
    assert metrics["feature_score.ret_1m"] < 0.1
    assert metrics["feature_detected.ret_1m"] == 0.0
    assert {f"feature_score.{name}" for name in FEATURES} <= metrics.keys()
    assert 0 < metrics["share"] <= 0.5


def test_window_below_min_rows_gives_only_the_counts():
    result = compute(
        frame(MIN_ROWS - 1, 2), frame(5000, 1), frame(5000, 1), frame(0, 3)
    )
    assert result.metrics == {"window_rows": MIN_ROWS - 1, "labeled_rows": 0.0}
    assert result.snapshots == {}


def test_full_window_reports_features_predictions_and_counts():
    result = compute(frame(300, 2), frame(5000, 1), frame(5000, 1), frame(0, 3))
    assert result.metrics["window_rows"] == 300
    assert "prediction_score.q0.5" in result.metrics
    assert "prediction_score.width_10_90" in result.metrics
    assert set(result.snapshots) == {"data_drift", "prediction_drift"}


def test_coverage_matches_hand_computed_values():
    labeled = pd.DataFrame(
        {
            "label": [0.0, 1.0, 2.0, 3.0],
            "q0.1": [0.5, 0.5, 0.5, 0.5],
            "q0.25": [1.0, 1.0, 1.0, 1.0],
            "q0.5": [1.5, 1.5, 1.5, 1.5],
            "q0.75": [2.5, 2.5, 2.5, 2.5],
            "q0.9": [5.0, 5.0, 5.0, 5.0],
        }
    )

    metrics = quality(labeled)

    assert metrics["labeled_rows"] == 4
    assert metrics["coverage.0.1"] == 0.25
    assert metrics["coverage.0.25"] == 0.5
    assert metrics["coverage.0.5"] == 0.5
    assert metrics["coverage.0.75"] == 0.75
    assert metrics["coverage.0.9"] == 1.0
    assert metrics["pinball_mean"] > 0
