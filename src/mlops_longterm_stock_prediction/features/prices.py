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
    df = prices.sort_values(["ticker", "date"]).copy()
    by_ticker = df.groupby("ticker")
    price = by_ticker["adj_close"]

    for name, days in TRADING_DAYS.items():
        df[f"ret_{name}"] = price.pct_change(days)

    daily_return = price.pct_change()
    df["vol_60d"] = daily_return.groupby(df["ticker"]).transform(
        lambda r: r.rolling(60).std()
    )

    peak = price.transform(lambda p: p.rolling(252, min_periods=1).max())
    drawdown = df["adj_close"] / peak - 1
    df["max_drawdown_12m"] = drawdown.groupby(df["ticker"]).transform(
        lambda d: d.rolling(252).min()
    )

    df["dollar_volume_20d"] = (
        (df["close"] * df["volume"])
        .groupby(df["ticker"])
        .transform(lambda v: v.rolling(20).mean())
    )

    benchmark = df.loc[df["ticker"] == BENCHMARK, ["date", "ret_3m", "ret_12m"]]
    df = df[df["ticker"] != BENCHMARK].merge(
        benchmark, on="date", how="left", suffixes=("", "_benchmark")
    )
    df["rel_ret_3m"] = df["ret_3m"] - df["ret_3m_benchmark"]
    df["rel_ret_12m"] = df["ret_12m"] - df["ret_12m_benchmark"]

    return df[["ticker", "date", *PRICE_FEATURES]].reset_index(drop=True)


if __name__ == "__main__":
    prices = pd.read_parquet("data_sample/silver_prices.parquet")
    features = price_features(prices)
    print(features.tail(3).T)
    print(features[PRICE_FEATURES].describe().T[["count", "mean", "min", "max"]])
    print("benchmark rows:", (features["ticker"] == BENCHMARK).sum())
