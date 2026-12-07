from dataclasses import dataclass, field
from datetime import datetime, timedelta

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset

from mlops_longterm_stock_prediction.features.build import FEATURES
from mlops_longterm_stock_prediction.model.metrics import evaluate

QUANTILES = [0.1, 0.25, 0.5, 0.75, 0.9]
CATEGORICAL = ["sector"]
NUMERIC = [name for name in FEATURES if name not in CATEGORICAL]
PREDICTION_COLUMNS = ["q0.5", "width_10_90"]
MIN_ROWS = 100
NUM_METHOD = "wasserstein"
CAT_METHOD = "jensenshannon"
# Evidently's default per-column cut; the alert uses the calibrated threshold.
DETECTION_DISTANCE = 0.1


@dataclass
class DriftResult:
    """Flat metrics keyed like 'feature_score.ret_12m', plus the Evidently
    snapshots for the HTML report."""

    metrics: dict[str, float]
    snapshots: dict = field(default_factory=dict)


def window_bounds(now: datetime, minutes: int) -> tuple[datetime, datetime]:
    """(end - minutes, end] with end = `now` rounded down to the schedule, so a pod
    that starts a few seconds or minutes late still reads the window of its tick
    and consecutive windows neither overlap nor leave gaps."""
    end = now.replace(second=0, microsecond=0)
    end -= timedelta(minutes=end.minute % minutes)
    return end - timedelta(minutes=minutes), end


def _report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    numeric: list[str],
    categorical: list[str],
):
    # Pinned to Evidently's large-reference defaults, so the method does not change
    # with the reference size. Wasserstein (normed by the reference std) sees the
    # scale shift that KS misses (eval/drift_calibration.json).
    columns = [*numeric, *categorical]
    definition = DataDefinition(
        numerical_columns=numeric, categorical_columns=categorical
    )
    report = Report(
        [
            DataDriftPreset(
                columns=columns,
                num_method=NUM_METHOD,
                cat_method=CAT_METHOD,
                threshold=DETECTION_DISTANCE,
            )
        ]
    )
    return report.run(
        Dataset.from_pandas(current[columns], data_definition=definition),
        Dataset.from_pandas(reference[columns], data_definition=definition),
    )


def _scores(snapshot) -> tuple[dict[str, float], float]:
    scores, share = {}, float("nan")
    for metric in snapshot.dict()["metrics"]:
        kind = metric["config"]["type"]
        if kind.endswith("ValueDrift"):
            scores[metric["config"]["column"]] = float(metric["value"])
        elif kind.endswith("DriftedColumnsCount"):
            share = float(metric["value"]["share"])
    return scores, share


def data_drift(reference: pd.DataFrame, current: pd.DataFrame):
    """Per-feature drift distance (higher = more drift), Evidently's detected flag
    and the share of drifted features."""
    snapshot = _report(reference, current, NUMERIC, CATEGORICAL)
    scores, share = _scores(snapshot)
    metrics = {"share": share}
    for name, score in scores.items():
        metrics[f"feature_score.{name}"] = score
        metrics[f"feature_detected.{name}"] = float(score >= DETECTION_DISTANCE)
    return metrics, snapshot


def prediction_frame(predictions: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "q0.5": predictions["q0.5"].to_numpy(),
            "width_10_90": (predictions["q0.9"] - predictions["q0.1"]).to_numpy(),
        }
    )


def prediction_drift(reference: pd.DataFrame, current: pd.DataFrame):
    """Both frames hold the model's quantile columns."""
    snapshot = _report(
        prediction_frame(reference), prediction_frame(current), PREDICTION_COLUMNS, []
    )
    scores, _ = _scores(snapshot)
    return {f"prediction_score.{c}": s for c, s in scores.items()}, snapshot


def quality(labeled: pd.DataFrame) -> dict[str, float]:
    """Coverage per quantile and mean pinball loss on rows with matured labels."""
    metrics = {"labeled_rows": float(len(labeled))}
    if labeled.empty:
        return metrics
    scores = evaluate(labeled["label"], labeled, QUANTILES)
    metrics |= {f"coverage.{q}": scores[f"coverage_q{q}"] for q in QUANTILES}
    metrics["pinball_mean"] = scores["pinball_mean"]
    return metrics


def compute(
    window: pd.DataFrame,
    reference: pd.DataFrame,
    reference_predictions: pd.DataFrame,
    labeled: pd.DataFrame,
    min_rows: int = MIN_ROWS,
) -> DriftResult:
    """`window` holds features and the served quantiles; below `min_rows` only
    the counts are reported."""
    metrics = {"window_rows": float(len(window))}
    if len(window) < min_rows:
        return DriftResult(metrics | {"labeled_rows": float(len(labeled))})
    features, data = data_drift(reference, window)
    predictions, pred = prediction_drift(reference_predictions, window)
    return DriftResult(
        metrics | features | predictions | quality(labeled),
        {"data_drift": data, "prediction_drift": pred},
    )
