import pandas as pd
import pytest
from conftest import TICKERS

from mlops_longterm_stock_prediction.features.fundamentals import (
    add_fundamentals,
    fiscal_year_snapshots,
)
from mlops_longterm_stock_prediction.features.prices import price_features


@pytest.fixture
def features(price_panel, fundamentals):
    out = add_fundamentals(
        price_features(price_panel, TICKERS),
        price_panel,
        fiscal_year_snapshots(fundamentals),
    )
    return out.set_index(["ticker", "date"])


def on(features, ticker, day):
    return features.loc[(ticker, pd.Timestamp(day))]


def test_snapshot_values_from_fiscal_year_facts(fundamentals):
    snapshots = fiscal_year_snapshots(fundamentals)
    aaa = snapshots[snapshots["ticker"] == "AAA"].reset_index(drop=True)
    assert list(aaa["filed"]) == [
        pd.Timestamp("2020-02-12"),
        pd.Timestamp("2021-02-10"),
    ]
    assert aaa.loc[1, "revenue_growth_yoy"] == pytest.approx(0.2)
    assert aaa.loc[1, "net_margin"] == pytest.approx(0.15)


def test_filing_is_not_visible_on_its_filing_date(features, price_panel):
    filing_day = on(features, "AAA", "2021-02-10")
    next_day = on(features, "AAA", "2021-02-11")
    assert filing_day["net_margin"] == pytest.approx(0.10)
    assert next_day["net_margin"] == pytest.approx(0.15)
    assert next_day["revenue_growth_yoy"] == pytest.approx(0.2)

    close = price_panel.set_index(["ticker", "date"])["close"]
    assert next_day["pe_trailing"] == pytest.approx(
        close[("AAA", pd.Timestamp("2021-02-11"))] / 3.0
    )


def test_no_fundamentals_before_the_first_filing(features):
    assert pd.isna(on(features, "AAA", "2020-02-12")["net_margin"])
    assert on(features, "AAA", "2020-02-13")["net_margin"] == pytest.approx(0.10)


def test_filing_older_than_450_days_gives_null(features):
    # BBB filed FY2019 on 2020-02-12; 2020-02-12 + 450 days = 2021-05-07.
    assert on(features, "BBB", "2021-05-07")["net_margin"] == pytest.approx(0.10)
    stale = on(features, "BBB", "2021-05-10")
    assert stale[["pe_trailing", "revenue_growth_yoy", "net_margin"]].isna().all()
