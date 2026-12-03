import pandas as pd

from mlops_longterm_stock_prediction.features.fundamentals import (
    FUNDAMENTAL_FEATURES,
    add_fundamentals,
    fiscal_year_snapshots,
)
from mlops_longterm_stock_prediction.features.prices import (
    PRICE_FEATURES,
    price_features,
)
from mlops_longterm_stock_prediction.universe import load_universe

FEATURE_VERSION = "v2"
FEATURES = [*PRICE_FEATURES, *FUNDAMENTAL_FEATURES, "sector"]


def build_features(prices: pd.DataFrame, fundamentals: pd.DataFrame) -> pd.DataFrame:
    prices = prices.assign(date=pd.to_datetime(prices["date"]))
    fundamentals = fundamentals.assign(
        filed=pd.to_datetime(fundamentals["filed"]),
        period_end=pd.to_datetime(fundamentals["period_end"]),
    )
    sectors = load_universe()[["ticker", "sector"]]

    features = add_fundamentals(
        price_features(prices, sectors["ticker"]),
        prices,
        fiscal_year_snapshots(fundamentals),
    )
    return (
        features.merge(sectors, on="ticker", how="left")
        .assign(feature_version=FEATURE_VERSION)
        .sort_values(["ticker", "date"])
        .reset_index(drop=True)[["ticker", "date", *FEATURES, "feature_version"]]
    )
