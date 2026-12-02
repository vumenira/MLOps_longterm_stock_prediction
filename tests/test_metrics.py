import numpy as np
import pandas as pd
import pytest

from mlops_longterm_stock_prediction.model.metrics import evaluate, pinball_loss

Y = np.array([0.1, -0.2, 0.05])
PRED = np.array([0.0, 0.0, 0.05])


def test_pinball_loss_low_quantile():
    # errors 0.1, -0.2, 0: 0.1*0.1 + 0.9*0.2 + 0 = 0.19
    assert pinball_loss(Y, PRED, 0.1) == pytest.approx(0.19 / 3)


def test_pinball_loss_high_quantile():
    # errors 0.1, -0.2, 0: 0.9*0.1 + 0.1*0.2 + 0 = 0.11
    assert pinball_loss(Y, PRED, 0.9) == pytest.approx(0.11 / 3)


def test_evaluate_coverage_and_interval_width():
    y = pd.Series([-0.2, 0.0, 0.1, 0.3])
    preds = pd.DataFrame({"q0.1": [-0.1] * 4, "q0.9": [0.2] * 4})
    metrics = evaluate(y, preds, [0.1, 0.9])
    assert metrics["coverage_q0.1"] == pytest.approx(0.25)
    assert metrics["coverage_q0.9"] == pytest.approx(0.75)
    assert metrics["interval_width_80"] == pytest.approx(0.3)
    assert metrics["pinball_mean"] == pytest.approx(
        (metrics["pinball_q0.1"] + metrics["pinball_q0.9"]) / 2
    )


def test_perfect_forecast():
    y = pd.Series(Y)
    preds = pd.DataFrame({"q0.1": Y, "q0.9": Y})
    metrics = evaluate(y, preds, [0.1, 0.9])
    assert metrics["pinball_mean"] == 0
    assert metrics["coverage_q0.1"] == 1
    assert metrics["interval_width_80"] == 0
