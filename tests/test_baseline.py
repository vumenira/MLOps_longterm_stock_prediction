import numpy as np
import pandas as pd
import pytest

from mlops_longterm_stock_prediction.model.baseline import MomentumBaseline

QUANTILES = [0.1, 0.25, 0.5, 0.75, 0.9]


@pytest.fixture
def training():
    rng = np.random.default_rng(42)
    X = pd.DataFrame({"ret_12m": rng.normal(0.1, 0.3, 2000)})
    y = pd.Series(0.5 * X["ret_12m"] + rng.normal(0, 0.1, 2000))
    return X, y


def test_predicted_quantiles_are_sorted(training):
    X, y = training
    preds = MomentumBaseline(QUANTILES, buckets=5).fit(X, y).predict(X)
    assert list(preds.columns) == [f"q{q}" for q in QUANTILES]
    assert (np.diff(preds.to_numpy(), axis=1) >= 0).all()


def test_higher_momentum_bucket_gets_higher_median(training):
    X, y = training
    model = MomentumBaseline(QUANTILES, buckets=5).fit(X, y)
    preds = model.predict(pd.DataFrame({"ret_12m": [-0.5, 0.8]}))
    assert preds["q0.5"].iloc[0] < preds["q0.5"].iloc[1]


def test_row_without_ret_12m_gets_unconditional_quantiles(training):
    X, y = training
    model = MomentumBaseline(QUANTILES, buckets=5).fit(X, y)
    preds = model.predict(pd.DataFrame({"ret_12m": [np.nan, 0.1]}))
    assert preds.iloc[0].to_numpy() == pytest.approx(np.quantile(y, QUANTILES))
    assert preds.iloc[1].to_numpy() != pytest.approx(np.quantile(y, QUANTILES))
