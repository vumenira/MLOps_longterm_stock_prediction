from importlib.resources import files

import pandas as pd

BENCHMARK = "^GSPC"


def load_universe() -> pd.DataFrame:
    path = files("mlops_longterm_stock_prediction") / "data" / "universe.csv"
    return pd.read_csv(path, dtype={"cik": str})
