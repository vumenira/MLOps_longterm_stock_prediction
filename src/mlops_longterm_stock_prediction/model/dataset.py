from collections.abc import Iterable

import pandas as pd

from mlops_longterm_stock_prediction.universe import BENCHMARK


def excess_return_labels(
    prices: pd.DataFrame,
    horizon: int,
    tickers: Iterable[str],
    benchmark: str = BENCHMARK,
) -> pd.DataFrame:
    """Stock minus benchmark total return over the next `horizon` trading days,
    for `tickers` only.

    `label_end` is the date the label becomes known; rows near the end of the
    history have no label yet (NaN).
    """
    df = prices[["ticker", "date", "adj_close"]].sort_values(["ticker", "date"])
    by_ticker = df.groupby("ticker")
    df["forward_return"] = by_ticker["adj_close"].shift(-horizon) / df["adj_close"] - 1
    df["label_end"] = by_ticker["date"].shift(-horizon)

    benchmark_returns = df.loc[df["ticker"] == benchmark, ["date", "forward_return"]]
    df = df[df["ticker"].isin(list(tickers))].merge(
        benchmark_returns, on="date", how="left", suffixes=("", "_benchmark")
    )
    df["label"] = df["forward_return"] - df["forward_return_benchmark"]
    return df[["ticker", "date", "label_end", "label"]]


def split_by_time(data: pd.DataFrame, split: dict) -> dict[str, pd.DataFrame]:
    """Time split with purging: a row is used only if its label window ends
    before the next period starts, so overlapping 6-month windows cannot leak."""
    s = {k: pd.Timestamp(v) for k, v in split.items()}
    labeled = data.dropna(subset=["label"])
    date, label_end = labeled["date"], labeled["label_end"]
    return {
        "train": labeled[
            date.between(s["train_start"], s["train_end"])
            & (label_end < s["validation_start"])
        ],
        "validation": labeled[
            date.between(s["validation_start"], s["validation_end"])
            & (label_end < s["test_start"])
        ],
        "test": labeled[date.between(s["test_start"], s["test_end"])],
    }
