import numpy as np
import pandas as pd


def pinball_loss(y: np.ndarray, pred: np.ndarray, q: float) -> float:
    diff = y - pred
    return float(np.mean(np.maximum(q * diff, (q - 1) * diff)))


def evaluate(y: pd.Series, preds: pd.DataFrame, quantiles: list[float]) -> dict:
    """preds has one column per quantile, named like 'q0.1'."""
    y = y.to_numpy()
    metrics = {}
    for q in quantiles:
        p = preds[f"q{q}"].to_numpy()
        metrics[f"pinball_q{q}"] = pinball_loss(y, p, q)
        metrics[f"coverage_q{q}"] = float(np.mean(y <= p))
    metrics["pinball_mean"] = float(
        np.mean([metrics[f"pinball_q{q}"] for q in quantiles])
    )
    metrics["interval_width_80"] = float(
        np.mean(preds[f"q{quantiles[-1]}"] - preds[f"q{quantiles[0]}"])
    )
    return metrics
