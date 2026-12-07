import math

import pandas as pd

from mlops_longterm_stock_prediction.features.build import FEATURES
from mlops_longterm_stock_prediction.monitoring.windows import shift_rows


def prepare_batch(
    replay: pd.DataFrame,
    batch: str,
    rows: int,
    period: str = "test",
    feature: str = "ret_12m",
    factor: float = 1.5,
    fraction: float = 0.3,
    seed: int = 42,
) -> pd.DataFrame:
    """Held-out rows to send, with a `shifted` flag. Both batches draw the same
    seeded rows, so the shifted window differs from the clean one only by the
    injected shift."""
    pool = replay[replay["period"] == period]
    sent = pool.sample(n=rows, random_state=seed).reset_index(drop=True)
    sent["shifted"] = False
    if batch == "shifted":
        sent, chosen = shift_rows(sent, feature, factor, fraction, seed)
        sent.loc[chosen, "shifted"] = True
    elif batch != "clean":
        raise ValueError(f"batch must be clean or shifted, got {batch!r}")
    return sent


def request_bodies(sent: pd.DataFrame, size: int = 20) -> list[dict]:
    def value(name, v):
        if name == "sector":
            return None if pd.isna(v) else str(v)
        return None if v is None or math.isnan(v) else float(v)

    rows = [
        {
            "ticker": row["ticker"],
            "as_of": pd.Timestamp(row["as_of"]).date().isoformat(),
            "features": {name: value(name, row[name]) for name in FEATURES},
        }
        for row in sent.to_dict("records")
    ]
    return [{"rows": rows[i : i + size]} for i in range(0, len(rows), size)]
