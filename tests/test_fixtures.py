import pytest

from mlops_longterm_stock_prediction.universe import BENCHMARK


def test_price_panel_has_constant_daily_returns(price_panel):
    assert set(price_panel["ticker"]) == {"AAA", "BBB", BENCHMARK}
    daily = price_panel.groupby("ticker")["adj_close"].pct_change().dropna()
    aaa = daily[price_panel["ticker"] == "AAA"]
    assert aaa.to_numpy() == pytest.approx(0.001)


def test_fundamentals_have_known_filing_dates(fundamentals):
    filed = fundamentals.groupby("ticker")["filed"].unique()
    assert len(filed["AAA"]) == 2
    assert len(filed["BBB"]) == 1
