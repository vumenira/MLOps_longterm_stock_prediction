import pandas as pd

from mlops_longterm_stock_prediction.features.build import FEATURES
from mlops_longterm_stock_prediction.model.baseline import MomentumBaseline
from mlops_longterm_stock_prediction.model.dataset import (
    excess_return_labels,
    split_by_time,
)
from mlops_longterm_stock_prediction.model.metrics import evaluate
from mlops_longterm_stock_prediction.model.quantile_lgbm import QuantileLGBM


def make_dataset(features: pd.DataFrame, prices: pd.DataFrame, config: dict):
    features = features[features["feature_version"] == config["feature_version"]]
    labels = excess_return_labels(
        prices.assign(date=pd.to_datetime(prices["date"])), config["horizon_days"]
    )
    data = features.assign(date=pd.to_datetime(features["date"])).merge(
        labels, on=["ticker", "date"], how="inner"
    )
    return split_by_time(data, config["split"])


def train_and_evaluate(features: pd.DataFrame, prices: pd.DataFrame, config: dict):
    splits = make_dataset(features, prices, config)
    quantiles = config["quantiles"]
    train = splits["train"]

    models = {
        "baseline_momentum": MomentumBaseline(
            quantiles, config["baseline"]["momentum_buckets"]
        ).fit(train, train["label"]),
        "lightgbm_quantile": QuantileLGBM(quantiles, FEATURES, config["lightgbm"]).fit(
            train, train["label"]
        ),
    }

    results = {}
    for name, model in models.items():
        for split in ("validation", "test"):
            data = splits[split]
            metrics = evaluate(data["label"], model.predict(data), quantiles)
            results[(name, split)] = metrics
        if isinstance(model, QuantileLGBM):
            results[(name, "test")]["crossing_rate_raw"] = model.crossing_rate(
                splits["test"]
            )

    sizes = {split: len(df) for split, df in splits.items()}
    return models, results, sizes, splits


def per_year_pinball(model, data: pd.DataFrame, quantiles: list[float]) -> pd.Series:
    return data.groupby(data["date"].dt.year).apply(
        lambda d: evaluate(d["label"], model.predict(d), quantiles)["pinball_mean"]
    )
