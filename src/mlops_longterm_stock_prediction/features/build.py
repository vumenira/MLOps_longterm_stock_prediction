import pandas as pd

from mlops_longterm_stock_prediction.features.prices import price_features
from mlops_longterm_stock_prediction.universe import load_universe

FEATURE_VERSION = "v1"


def build_features(prices: pd.DataFrame, fundamentals: pd.DataFrame) -> pd.DataFrame:
    sectors = load_universe()[["ticker", "sector"]]
    return (
        price_features(prices)
        .merge(sectors, on="ticker", how="left")
        .assign(feature_version=FEATURE_VERSION)
        .sort_values(["ticker", "date"])
        .reset_index(drop=True)
    )
