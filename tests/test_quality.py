import numpy as np
import pandas as pd
from conftest import constant_growth

from mlops_longterm_stock_prediction.pipeline.quality import (
    PRICE_COLUMNS,
    check_fundamentals,
    check_prices,
)
from mlops_longterm_stock_prediction.universe import (
    BENCHMARK,
    listed_tickers,
    load_universe,
)

TICKERS = ["AAA", "BBB"]


def batch(make_prices, days=20):
    return make_prices({t: constant_growth(0.001, days=days) for t in TICKERS})


def test_clean_batch_passes(make_prices):
    assert check_prices(batch(make_prices), TICKERS) == []


def test_price_times_ten_fails_with_ticker_and_date(make_prices):
    # The same corruption as scripts/break_batch.sh.
    prices = batch(make_prices)
    day = prices["date"].iloc[10]
    broken = (prices["ticker"] == "AAA") & (prices["date"] == day)
    prices.loc[broken, PRICE_COLUMNS] *= 10

    failures = check_prices(prices, TICKERS)
    assert len(failures) == 1
    assert "daily move" in failures[0]
    assert "AAA" in failures[0]
    assert str(day.date()) in failures[0]
    assert "BBB" not in failures[0]


def test_missing_ticker_fails(make_prices):
    failures = check_prices(batch(make_prices), [*TICKERS, "CCC"])
    assert failures == ["prices: missing tickers ['CCC']"]


def test_ticker_listed_mid_batch_passes(make_prices):
    prices = make_prices(
        {
            "AAA": constant_growth(0.001, days=200),
            "BBB": constant_growth(0.001, days=100),
        }
    )
    late = prices["ticker"] == "BBB"
    prices.loc[late, "date"] += pd.offsets.BDay(100)
    assert check_prices(prices, TICKERS) == []


def test_stale_and_gappy_tickers_fail(make_prices):
    prices = batch(make_prices, days=40)
    stale = (prices["ticker"] == "AAA") & (prices["date"] == prices["date"].max())
    gaps = (prices["ticker"] == "BBB") & prices.index.isin(np.arange(25, 35) + 40)
    failures = check_prices(prices[~stale & ~gaps], TICKERS)
    assert any("stale tickers" in f and "AAA" in f for f in failures)
    assert any("gaps in" in f and "BBB" in f for f in failures)


def test_clean_fundamentals_pass(fundamentals):
    assert check_fundamentals(fundamentals) == []


def test_null_fundamentals_fail(fundamentals):
    fundamentals.loc[0, "value"] = np.nan
    failures = check_fundamentals(fundamentals)
    assert failures == ["fundamentals: nulls {'value': 1}"]


def test_filed_before_period_end_fails(fundamentals):
    fundamentals.loc[0, "filed"] = pd.Timestamp("2019-06-30")
    assert check_fundamentals(fundamentals) == [
        "fundamentals: filed before the period ended"
    ]


def universe_batch(make_prices, tickers):
    return make_prices({t: constant_growth(0.001, days=20) for t in tickers})


def test_batch_without_delisted_member_passes(make_prices):
    expected = [*listed_tickers(load_universe()), BENCHMARK]
    assert "AES" not in expected
    assert check_prices(universe_batch(make_prices, expected), expected) == []


def test_batch_missing_listed_member_still_fails(make_prices):
    expected = [*listed_tickers(load_universe()), BENCHMARK]
    present = [t for t in expected if t != "AAPL"]
    failures = check_prices(universe_batch(make_prices, present), expected)
    assert failures == ["prices: missing tickers ['AAPL']"]
