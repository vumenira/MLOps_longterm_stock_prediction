import lightgbm as lgb
import numpy as np
import pandas as pd

from mlops_longterm_stock_prediction.universe import load_universe


class QuantileLGBM:
    """One LightGBM model per quantile; outputs are sorted per row so the
    quantiles never cross."""

    def __init__(self, quantiles: list[float], features: list[str], params: dict):
        self.quantiles = quantiles
        self.features = features
        self.params = params

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "QuantileLGBM":
        X = self._prepare(X)
        self.models_ = {
            q: lgb.LGBMRegressor(objective="quantile", alpha=q, **self.params).fit(X, y)
            for q in self.quantiles
        }
        return self

    def predict_raw(self, X: pd.DataFrame) -> pd.DataFrame:
        X = self._prepare(X)
        return pd.DataFrame(
            {f"q{q}": model.predict(X) for q, model in self.models_.items()},
            index=X.index,
        )

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        raw = self.predict_raw(X)
        return pd.DataFrame(
            np.sort(raw.to_numpy(), axis=1), index=raw.index, columns=raw.columns
        )

    def crossing_rate(self, X: pd.DataFrame) -> float:
        raw = self.predict_raw(X).to_numpy()
        return float(np.mean((np.diff(raw, axis=1) < 0).any(axis=1)))

    def _prepare(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X[self.features].copy()
        if "sector" in X:
            sectors = sorted(load_universe()["sector"].unique())
            X["sector"] = pd.Categorical(X["sector"], categories=sectors)
        return X
