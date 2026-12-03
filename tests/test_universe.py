import pandas as pd

from mlops_longterm_stock_prediction.universe import listed_tickers, load_universe


def test_aes_is_delisted_member():
    universe = load_universe().set_index("ticker")
    assert len(universe) == 100
    assert universe.loc["AES", "delisted_on"] == pd.Timestamp("2026-12-02")
    assert universe["delisted_on"].notna().sum() == 1


def test_listed_tickers_exclude_delisted():
    listed = listed_tickers(load_universe())
    assert len(listed) == 99
    assert "AES" not in listed
