import numpy as np
import pandas as pd
import pytest

from mlops_longterm_stock_prediction.universe import BENCHMARK

START = "2020-01-01"
DAYS = 600

TICKERS = ["AAA", "BBB"]
DAILY_GROWTH = {"AAA": 0.001, "BBB": -0.0005, BENCHMARK: 0.0004}


def make_prices(paths: dict[str, np.ndarray], start: str = START) -> pd.DataFrame:
    frames = []
    for ticker, price in paths.items():
        price = np.asarray(price, dtype=float)
        frames.append(
            pd.DataFrame(
                {
                    "ticker": ticker,
                    "date": pd.bdate_range(start, periods=len(price)),
                    "open": price,
                    "high": price * 1.01,
                    "low": price * 0.99,
                    "close": price,
                    "adj_close": price,
                    "volume": 1000.0,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def constant_growth(rate: float, days: int = DAYS, first: float = 100.0) -> np.ndarray:
    return first * (1 + rate) ** np.arange(days)


@pytest.fixture(name="make_prices")
def make_prices_fixture():
    return make_prices


@pytest.fixture
def price_panel() -> pd.DataFrame:
    """AAA and BBB plus the benchmark, each with a constant daily return, so
    every n-day return is (1 + r) ** n - 1."""
    return make_prices({t: constant_growth(r) for t, r in DAILY_GROWTH.items()})


def fact(ticker, metric, period_end, value, filed, period="FY", tag=None):
    end = pd.Timestamp(period_end)
    start = {"FY": end - pd.Timedelta(days=364), "Q": end - pd.Timedelta(days=90)}
    return {
        "ticker": ticker,
        "metric": metric,
        "tag": tag or metric,
        "period": period,
        "period_start": start.get(period, pd.NaT),
        "period_end": end,
        "value": value,
        "form": "10-K" if period == "FY" else "10-Q",
        "filed": pd.Timestamp(filed),
        "accn": f"{ticker}-{filed}",
    }


@pytest.fixture
def fundamentals() -> pd.DataFrame:
    """Silver fundamentals: AAA files FY2019 on 2020-02-12 and FY2020 on
    2021-02-10; BBB files only FY2019, so it goes stale after 450 days."""
    rows = []
    for ticker, filed, end, revenue, income, eps in [
        ("AAA", "2020-02-12", "2019-12-31", 100.0, 10.0, 2.0),
        ("AAA", "2021-02-10", "2020-12-31", 120.0, 18.0, 3.0),
        ("BBB", "2020-02-12", "2019-12-31", 50.0, 5.0, 1.0),
    ]:
        rows += [
            fact(ticker, "revenue", end, revenue, filed),
            fact(ticker, "net_income", end, income, filed),
            fact(ticker, "eps_diluted", end, eps, filed),
        ]
    return pd.DataFrame(rows)
