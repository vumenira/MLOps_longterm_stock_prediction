import numpy as np
import pandas as pd

from mlops_longterm_stock_prediction.features.build import FEATURES
from scripts.export_features import latest_rows, row_features, snapshot_metadata


def synthetic() -> pd.DataFrame:
    rows = []
    for ticker, dates in {
        "AAA": ["2026-10-30", "2026-11-30"],
        "BBB": ["2026-11-27"],
    }.items():
        for i, date in enumerate(dates):
            row = {name: float(i) for name in FEATURES if name != "sector"}
            row |= {"ticker": ticker, "date": date, "sector": "Health Care"}
            rows.append(row)
    frame = pd.DataFrame(rows)
    frame.loc[frame["ticker"] == "BBB", "pe_trailing"] = np.nan
    return frame


def test_latest_row_per_ticker():
    latest = latest_rows(synthetic())

    assert latest["ticker"].tolist() == ["AAA", "BBB"]
    assert latest["as_of"].tolist() == ["2026-11-30", "2026-11-27"]
    assert latest.loc[0, "ret_1m"] == 1.0
    assert list(latest.columns) == ["ticker", "as_of", *FEATURES]


def test_nan_becomes_none():
    latest = latest_rows(synthetic())
    values = row_features(latest.iloc[1])

    assert values["pe_trailing"] is None
    assert values["sector"] == "Health Care"
    assert set(values) == set(FEATURES)


def test_metadata():
    latest = latest_rows(synthetic())
    meta = snapshot_metadata(latest, "stocks.gold.features", 10)

    assert meta["data_version"] == "stocks.gold.features@v10"
    assert meta["n_tickers"] == 2 and meta["max_as_of"] == "2026-11-30"
    assert meta["exported_at"]
