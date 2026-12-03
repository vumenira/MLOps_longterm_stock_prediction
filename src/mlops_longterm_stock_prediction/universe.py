from importlib.resources import files

import pandas as pd

BENCHMARK = "SPY"


def load_universe() -> pd.DataFrame:
    path = files("mlops_longterm_stock_prediction") / "data" / "universe.csv"
    return pd.read_csv(path, dtype={"cik": str}, parse_dates=["delisted_on"])


def listed_tickers(universe: pd.DataFrame) -> list[str]:
    """Members still traded. Delisted ones keep their history in silver, but
    Yahoo returns no prices for them, so they are not downloaded or expected."""
    return list(universe.loc[universe["delisted_on"].isna(), "ticker"])
