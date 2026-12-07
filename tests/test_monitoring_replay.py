import numpy as np
import pandas as pd
import pytest

from mlops_longterm_stock_prediction.features.build import FEATURES
from mlops_longterm_stock_prediction.monitoring.replay import (
    prepare_batch,
    request_bodies,
)


@pytest.fixture
def replay():
    rng = np.random.default_rng(0)
    rows = 400
    frame = pd.DataFrame({name: rng.normal(size=rows) for name in FEATURES})
    frame["sector"] = "Energy"
    frame["ticker"] = [f"T{i}" for i in range(rows)]
    frame["as_of"] = pd.Timestamp("2024-01-02")
    frame["period"] = ["test"] * 300 + ["validation"] * 100
    return frame


def test_shifted_scales_exactly_the_seeded_30_percent_of_ret_12m(replay):
    clean = prepare_batch(replay, "clean", 200)
    shifted = prepare_batch(replay, "shifted", 200)

    changed = shifted["shifted"]
    assert changed.sum() == 60
    np.testing.assert_allclose(
        shifted.loc[changed, "ret_12m"], clean.loc[changed, "ret_12m"] * 1.5
    )
    pd.testing.assert_frame_equal(
        shifted.drop(columns="shifted")[~changed],
        clean.drop(columns="shifted")[~changed],
    )
    others = [c for c in shifted.columns if c not in ("ret_12m", "shifted")]
    pd.testing.assert_frame_equal(shifted[others], clean[others])
    assert set(shifted["period"]) == {"test"}


def test_the_seed_fixes_the_shifted_rows(replay):
    first = prepare_batch(replay, "shifted", 200, seed=7)
    second = prepare_batch(replay, "shifted", 200, seed=7)
    pd.testing.assert_frame_equal(first, second)


def test_bodies_hold_20_rows_with_nulls_for_missing_values(replay):
    sent = prepare_batch(replay, "clean", 45)
    sent.loc[0, "pe_trailing"] = np.nan

    bodies = request_bodies(sent)

    assert [len(b["rows"]) for b in bodies] == [20, 20, 5]
    first = bodies[0]["rows"][0]
    assert first["features"]["pe_trailing"] is None
    assert first["as_of"] == "2024-01-02"
    assert set(first["features"]) == set(FEATURES)
