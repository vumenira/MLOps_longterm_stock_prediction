import numpy as np
import pytest
from conftest import constant_growth

from mlops_longterm_stock_prediction.features.prices import price_features
from mlops_longterm_stock_prediction.universe import BENCHMARK


def rows_of(features, ticker):
    return features[features["ticker"] == ticker].reset_index(drop=True)


def test_returns_on_constant_growth(price_panel):
    aaa = rows_of(price_features(price_panel), "AAA")
    for name, days in {"1m": 21, "3m": 63, "6m": 126, "12m": 252}.items():
        assert aaa[f"ret_{name}"].iloc[:days].isna().all()
        assert aaa[f"ret_{name}"].iloc[days:].to_numpy() == pytest.approx(
            1.001**days - 1
        )


def test_returns_relative_to_benchmark(price_panel):
    aaa = rows_of(price_features(price_panel), "AAA")
    assert aaa["rel_ret_3m"].iloc[63:].to_numpy() == pytest.approx(
        1.001**63 - 1.0004**63
    )
    assert aaa["rel_ret_12m"].iloc[252:].to_numpy() == pytest.approx(
        1.001**252 - 1.0004**252
    )


def test_benchmark_is_not_a_feature_row(price_panel):
    features = price_features(price_panel)
    assert set(features["ticker"]) == {"AAA", "BBB"}
    assert len(features) == 2 * len(price_panel) // 3


def test_vol_60d_of_alternating_returns(make_prices):
    daily = np.where(np.arange(1, 200) % 2 == 0, 0.01, -0.01)
    price = 100 * np.concatenate([[1.0], np.cumprod(1 + daily)])
    prices = make_prices({"AAA": price, BENCHMARK: constant_growth(0.0, days=200)})
    vol = rows_of(price_features(prices), "AAA")["vol_60d"]
    assert vol.iloc[:60].isna().all()
    assert vol.iloc[60:].to_numpy() == pytest.approx(0.01 * np.sqrt(60 / 59))


def test_max_drawdown_12m(make_prices):
    price = np.concatenate(
        [
            np.linspace(100, 125, 100),
            np.linspace(125, 100, 51)[1:],
            np.linspace(100, 130, 151)[1:],
        ]
    )
    prices = make_prices({"AAA": price, BENCHMARK: constant_growth(0.0, days=300)})
    drawdown = rows_of(price_features(prices), "AAA")["max_drawdown_12m"]
    assert drawdown.iloc[:251].isna().all()
    assert drawdown.iloc[251:].to_numpy() == pytest.approx(100 / 125 - 1)
