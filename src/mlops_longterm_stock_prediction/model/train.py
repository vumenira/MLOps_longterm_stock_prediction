import pandas as pd

from mlops_longterm_stock_prediction.features.build import FEATURES
from mlops_longterm_stock_prediction.model.baseline import MomentumBaseline
from mlops_longterm_stock_prediction.model.dataset import (
    excess_return_labels,
    split_by_time,
)
from mlops_longterm_stock_prediction.model.metrics import evaluate
from mlops_longterm_stock_prediction.model.quantile_lgbm import QuantileLGBM
from mlops_longterm_stock_prediction.universe import load_universe

MODEL_KINDS = (
    "baseline_momentum",
    "lightgbm_quantile",
    "gru_quantile",
    "lstm_quantile",
)
CONFIG_SECTION = {
    "baseline_momentum": "baseline",
    "lightgbm_quantile": "lightgbm",
    "gru_quantile": "rnn",
    "lstm_quantile": "rnn",
}


def parse_kinds(text: str) -> tuple[str, ...]:
    kinds = tuple(k.strip() for k in text.split(",") if k.strip())
    unknown = set(kinds) - set(MODEL_KINDS)
    if not kinds or unknown:
        raise ValueError(f"kinds must be a subset of {MODEL_KINDS}, got {text!r}")
    return kinds


def make_dataset(features: pd.DataFrame, prices: pd.DataFrame, config: dict):
    """Returns the splits and the full labeled panel (sequence models read history
    from it)."""
    features = features[features["feature_version"] == config["feature_version"]]
    labels = excess_return_labels(
        prices.assign(date=pd.to_datetime(prices["date"])),
        config["horizon_days"],
        load_universe()["ticker"],
    )
    data = (
        features.assign(date=pd.to_datetime(features["date"]))
        .merge(labels, on=["ticker", "date"], how="inner")
        .reset_index(drop=True)
    )
    return split_by_time(data, config["split"]), data


def build_model(kind: str, config: dict):
    quantiles = config["quantiles"]
    if kind == "baseline_momentum":
        return MomentumBaseline(quantiles, config["baseline"]["momentum_buckets"])
    if kind == "lightgbm_quantile":
        return QuantileLGBM(quantiles, FEATURES, config["lightgbm"])
    from mlops_longterm_stock_prediction.model.rnn import QuantileRNN

    return QuantileRNN(quantiles, {**config["rnn"], "cell": kind.split("_")[0]})


def predict_split(model, panel: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    if getattr(model, "needs_history", False):
        return model._predict_rows(panel, rows.index)
    return model.predict(rows)


def train_and_evaluate(
    features: pd.DataFrame,
    prices: pd.DataFrame,
    config: dict,
    kinds: tuple[str, ...] = MODEL_KINDS,
):
    splits, panel = make_dataset(features, prices, config)
    quantiles = config["quantiles"]
    train = splits["train"]

    models, results = {}, {}
    for kind in kinds:
        model = build_model(kind, config)
        if getattr(model, "needs_history", False):
            model.fit(
                train, train["label"], panel=panel, validation=splits["validation"]
            )
        else:
            model.fit(train, train["label"])
        models[kind] = model

        for split in ("validation", "test"):
            rows = splits[split]
            preds = predict_split(model, panel, rows)
            results[(kind, split)] = evaluate(rows["label"], preds, quantiles)
        if isinstance(model, QuantileLGBM):
            results[(kind, "test")]["crossing_rate_raw"] = model.crossing_rate(
                splits["test"]
            )
        if hasattr(model, "best_epoch_"):
            results[(kind, "validation")]["best_epoch"] = model.best_epoch_

    sizes = {split: len(df) for split, df in splits.items()}
    return models, results, sizes, splits


def per_year_pinball(model, data: pd.DataFrame, quantiles: list[float]) -> pd.Series:
    return data.groupby(data["date"].dt.year).apply(
        lambda d: evaluate(d["label"], model.predict(d), quantiles)["pinball_mean"]
    )
