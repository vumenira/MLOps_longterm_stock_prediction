import numpy as np
import pandas as pd


class MomentumBaseline:
    """Rule: the label quantiles observed in training for stocks in the same
    12-month momentum bucket."""

    def __init__(self, quantiles: list[float], buckets: int):
        self.quantiles = quantiles
        self.buckets = buckets

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "MomentumBaseline":
        self.edges_ = np.nanquantile(
            X["ret_12m"], np.linspace(0, 1, self.buckets + 1)[1:-1]
        )
        bucket = self._bucket(X)
        self.table_ = y.groupby(bucket).quantile(self.quantiles).unstack()
        self.fallback_ = y.quantile(self.quantiles)
        return self

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        rows = self.table_.reindex(self._bucket(X)).to_numpy(copy=True)
        missing = np.isnan(rows).any(axis=1)
        rows[missing] = self.fallback_.to_numpy()
        return pd.DataFrame(
            rows, index=X.index, columns=[f"q{q}" for q in self.quantiles]
        )

    def _bucket(self, X: pd.DataFrame) -> pd.Series:
        bucket = pd.Series(np.digitize(X["ret_12m"], self.edges_), index=X.index)
        return bucket.where(X["ret_12m"].notna(), -1)
