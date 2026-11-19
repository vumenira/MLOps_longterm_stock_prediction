import pandas as pd

from mlops_longterm_stock_prediction.universe import BENCHMARK

TRADING_DAYS = {"1m": 21, "3m": 63, "6m": 126, "12m": 252}

PRICE_FEATURES = [
    "ret_1m",
    "ret_3m",
    "ret_6m",
    "ret_12m",
    "vol_60d",
    "max_drawdown_12m",
    "rel_ret_3m",
    "rel_ret_12m",
    "dollar_volume_20d",
]


def price_features(prices: pd.DataFrame) -> pd.DataFrame:
    """One row per (ticker, date) of the stocks (not the benchmark), PRICE_FEATURES."""
    raise NotImplementedError


if __name__ == "__main__":
    prices = pd.read_parquet("data_sample/silver_prices.parquet")
    features = price_features(prices)
    print(features.tail(3).T)
    print(features[PRICE_FEATURES].describe().T[["count", "mean", "min", "max"]])
    print("benchmark rows:", (features["ticker"] == BENCHMARK).sum())
