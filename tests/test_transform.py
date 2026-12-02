import pandas as pd
import pytest
from conftest import constant_growth

from mlops_longterm_stock_prediction.pipeline.transform import (
    FUNDAMENTAL_COLUMNS,
    clean_fundamentals,
    clean_prices,
    period_type,
)

REVENUE = "Revenues"


def raw_fact(start, end, value, form="10-K", filed="2021-02-10", tag=REVENUE):
    return {
        "ticker": "AAA",
        "tag": tag,
        "start": pd.Timestamp(start) if start else pd.NaT,
        "end": pd.Timestamp(end),
        "value": value,
        "form": form,
        "filed": pd.Timestamp(filed),
        "accn": f"{form}-{filed}",
    }


def test_only_10k_and_10q_filings_are_kept():
    facts = pd.DataFrame(
        [
            raw_fact("2020-01-01", "2020-12-31", 100.0, form="10-K"),
            raw_fact("2020-10-01", "2020-12-31", 30.0, form="8-K"),
            raw_fact("2020-07-01", "2020-09-30", 25.0, form="10-Q/A"),
        ]
    )
    clean = clean_fundamentals(facts)
    assert sorted(clean["form"]) == ["10-K", "10-Q/A"]


def test_first_filed_value_is_kept():
    facts = pd.DataFrame(
        [
            raw_fact(
                "2020-01-01", "2020-12-31", 105.0, form="10-K/A", filed="2021-06-01"
            ),
            raw_fact("2020-01-01", "2020-12-31", 100.0, filed="2021-02-10"),
        ]
    )
    clean = clean_fundamentals(facts)
    assert len(clean) == 1
    assert clean.loc[0, "value"] == 100.0
    assert clean.loc[0, "filed"] == pd.Timestamp("2021-02-10")


def test_only_quarters_fiscal_years_and_balances_are_kept():
    facts = pd.DataFrame(
        [
            raw_fact("2020-01-01", "2020-12-31", 100.0),
            raw_fact("2020-07-01", "2020-09-30", 25.0, form="10-Q"),
            raw_fact("2020-01-01", "2020-06-30", 48.0, form="10-Q"),
            raw_fact("2020-01-01", "2020-09-30", 73.0, form="10-Q"),
            raw_fact(None, "2020-12-31", 500.0, tag="StockholdersEquity"),
        ]
    )
    clean = clean_fundamentals(facts).set_index("value")
    assert sorted(clean.index) == [25.0, 100.0, 500.0]
    assert clean.loc[100.0, "period"] == "FY"
    assert clean.loc[25.0, "period"] == "Q"
    assert clean.loc[500.0, "period"] == "instant"
    assert clean.loc[500.0, "metric"] == "equity"


def test_clean_fundamentals_columns():
    facts = pd.DataFrame([raw_fact("2020-01-01", "2020-12-31", 100.0)])
    clean = clean_fundamentals(facts)
    assert list(clean.columns) == FUNDAMENTAL_COLUMNS
    assert clean.loc[0, "metric"] == "revenue"


@pytest.mark.parametrize(
    ("days", "expected"),
    [
        (79, None),
        (80, "Q"),
        (100, "Q"),
        (101, None),
        (181, None),
        (350, "FY"),
        (380, "FY"),
        (381, None),
    ],
)
def test_period_type_boundaries(days, expected):
    start = pd.Series([pd.Timestamp("2020-01-01")])
    end = start + pd.Timedelta(days=days)
    result = period_type(start, end).iloc[0]
    assert (pd.isna(result) and expected is None) or result == expected


def test_clean_prices_drops_duplicates_and_normalizes_dates(make_prices):
    prices = make_prices(
        {"BBB": constant_growth(0.0, days=3), "AAA": constant_growth(0.0, days=3)}
    )
    revised = prices.iloc[[0]].assign(adj_close=99.0)
    prices["date"] += pd.Timedelta(hours=5)
    revised["date"] += pd.Timedelta(hours=5)

    clean = clean_prices(pd.concat([prices, revised], ignore_index=True))
    assert len(clean) == 6
    assert list(clean["ticker"]) == ["AAA"] * 3 + ["BBB"] * 3
    assert (clean["date"] == clean["date"].dt.normalize()).all()
    first_bbb = clean[clean["ticker"] == "BBB"].iloc[0]
    assert first_bbb["adj_close"] == 99.0
