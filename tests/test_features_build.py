import pandas as pd
from conftest import constant_growth, fact

from mlops_longterm_stock_prediction.features.build import (
    FEATURE_VERSION,
    build_features,
)
from mlops_longterm_stock_prediction.model.config import load_config
from mlops_longterm_stock_prediction.universe import BENCHMARK, load_universe


def test_built_features_are_v2_universe_rows_only(make_prices):
    stocks = list(load_universe()["ticker"][:2])
    paths = {t: constant_growth(0.001, days=300) for t in [*stocks, BENCHMARK]}
    prices = make_prices({**paths, "^GSPC": constant_growth(0.0003, days=300)})
    fundamentals = pd.DataFrame(
        [
            fact(t, metric, "2019-12-31", 10.0, "2020-02-12")
            for t in stocks
            for metric in ("revenue", "net_income", "eps_diluted")
        ]
    )

    features = build_features(prices, fundamentals)

    assert FEATURE_VERSION == "v2"
    assert set(features["feature_version"]) == {"v2"}
    assert set(features["ticker"]) == set(stocks)
    assert load_config()["feature_version"] == FEATURE_VERSION


def test_delisted_member_keeps_history_up_to_last_price(make_prices):
    prices = make_prices(
        {
            "AAPL": constant_growth(0.001, days=300),
            "AES": constant_growth(0.0005, days=200),
            BENCHMARK: constant_growth(0.0004, days=300),
        }
    )
    fundamentals = pd.DataFrame(
        [
            fact(t, metric, "2019-12-31", 10.0, "2020-02-12")
            for t in ("AAPL", "AES")
            for metric in ("revenue", "net_income", "eps_diluted")
        ]
    )

    features = build_features(prices, fundamentals)

    aes = features[features["ticker"] == "AES"]
    last_price = prices.loc[prices["ticker"] == "AES", "date"].max()
    assert len(aes) == 200
    assert aes["date"].max() == last_price
    assert (features.loc[features["ticker"] == "AAPL", "date"] > last_price).any()
