import numpy as np
import pandas as pd
import pytest
from conftest import constant_growth

from mlops_longterm_stock_prediction.model.dataset import (
    excess_return_labels,
    split_by_time,
)
from mlops_longterm_stock_prediction.universe import BENCHMARK

HORIZON = 21
SPLIT = {
    "train_start": "2020-01-01",
    "train_end": "2020-12-31",
    "validation_start": "2021-01-01",
    "validation_end": "2021-06-30",
    "test_start": "2021-07-01",
    "test_end": "2022-12-31",
}


def growth_over_horizon(total: float) -> float:
    return (1 + total) ** (1 / HORIZON) - 1


def test_label_is_stock_minus_benchmark_forward_return(make_prices):
    prices = make_prices(
        {
            "AAA": constant_growth(growth_over_horizon(0.10), days=100),
            BENCHMARK: constant_growth(growth_over_horizon(0.05), days=100),
        }
    )
    labels = excess_return_labels(prices, HORIZON).dropna(subset=["label"])
    assert len(labels) == 100 - HORIZON
    assert labels["label"].to_numpy() == pytest.approx(0.05)


def test_label_on_fixture_panel(price_panel):
    labels = excess_return_labels(price_panel, HORIZON)
    aaa = labels[labels["ticker"] == "AAA"].dropna(subset=["label"])
    expected = 1.001**HORIZON - 1.0004**HORIZON
    assert aaa["label"].to_numpy() == pytest.approx(expected)


def test_label_end_is_horizon_trading_days_later(price_panel):
    labels = excess_return_labels(price_panel, HORIZON)
    dates = pd.Series(sorted(price_panel["date"].unique()))
    aaa = labels[labels["ticker"] == "AAA"].reset_index(drop=True)
    assert aaa.loc[0, "date"] == dates[0]
    assert aaa.loc[0, "label_end"] == dates[HORIZON]
    assert aaa.loc[10, "label_end"] == dates[10 + HORIZON]


def test_last_horizon_rows_have_no_label(price_panel):
    labels = excess_return_labels(price_panel, HORIZON)
    for _, rows in labels.groupby("ticker"):
        tail = rows.sort_values("date").tail(HORIZON + 1)
        assert pd.notna(tail["label"].iloc[0])
        assert tail["label"].iloc[1:].isna().all()
        assert tail["label_end"].iloc[1:].isna().all()


def test_benchmark_is_not_a_labeled_row(price_panel):
    labels = excess_return_labels(price_panel, HORIZON)
    assert BENCHMARK not in set(labels["ticker"])


def test_split_purges_rows_whose_label_window_crosses_the_next_period(price_panel):
    labels = excess_return_labels(price_panel, HORIZON)
    parts = split_by_time(labels, SPLIT)
    validation_start = pd.Timestamp(SPLIT["validation_start"])
    test_start = pd.Timestamp(SPLIT["test_start"])

    train_dates = parts["train"]["date"]
    last_kept = validation_start - pd.offsets.BDay(HORIZON + 1)
    assert train_dates.max() == last_kept
    assert (parts["train"]["label_end"] < validation_start).all()
    purged = labels[
        (labels["date"] > last_kept)
        & (labels["date"] <= pd.Timestamp(SPLIT["train_end"]))
    ]
    assert not purged.empty
    assert not purged.index.isin(parts["train"].index).any()

    assert (parts["validation"]["label_end"] < test_start).all()
    assert parts["validation"]["date"].max() == test_start - pd.offsets.BDay(
        HORIZON + 1
    )


def test_split_keeps_all_labeled_test_rows(price_panel):
    labels = excess_return_labels(price_panel, HORIZON)
    parts = split_by_time(labels, SPLIT)
    in_test = labels["date"] >= pd.Timestamp(SPLIT["test_start"])
    assert len(parts["test"]) == labels[in_test]["label"].notna().sum()
    assert parts["test"]["label"].notna().all()
    assert np.intersect1d(parts["train"].index, parts["test"].index).size == 0
