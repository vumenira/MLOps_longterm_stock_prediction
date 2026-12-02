import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch", reason="PyTorch is installed only in training jobs")

from mlops_longterm_stock_prediction.model.rnn import (
    SEQUENCE_FEATURES,
    QuantileRNN,
)

QUANTILES = [0.1, 0.5, 0.9]
PARAMS = {
    "cell": "gru",
    "sequence_length": 5,
    "hidden": 4,
    "dropout": 0.0,
    "learning_rate": 0.01,
    "weight_decay": 0.0,
    "batch_size": 32,
    "max_epochs": 3,
    "patience": 2,
    "train_stride": 1,
    "seed": 0,
    "threads": 1,
}


@pytest.fixture
def panel():
    rng = np.random.default_rng(0)
    frames = []
    for ticker in ["AAA", "BBB"]:
        frame = pd.DataFrame(
            rng.normal(size=(80, len(SEQUENCE_FEATURES))), columns=SEQUENCE_FEATURES
        )
        frame.insert(0, "date", pd.bdate_range("2020-01-01", periods=80))
        frame.insert(0, "ticker", ticker)
        frames.append(frame)
    out = pd.concat(frames, ignore_index=True)
    out["label"] = 0.1 * out["ret_12m"] + rng.normal(0, 0.05, len(out))
    return out


def fit(panel, cell="gru"):
    train = panel[panel["date"] < "2020-03-15"]
    validation = panel[panel["date"] >= "2020-03-15"]
    model = QuantileRNN(QUANTILES, {**PARAMS, "cell": cell})
    return model.fit(train, train["label"], panel, validation)


@pytest.mark.parametrize("cell", ["gru", "lstm"])
def test_fit_and_predict_sorted_quantiles(panel, cell):
    preds = fit(panel, cell).predict(panel)
    assert preds.shape == (len(panel), len(QUANTILES))
    assert list(preds.columns) == [f"q{q}" for q in QUANTILES]
    assert preds.notna().all(axis=None)
    assert (np.diff(preds.to_numpy(), axis=1) >= 0).all()


def test_same_seed_gives_same_predictions(panel):
    first = fit(panel).predict(panel)
    second = fit(panel).predict(panel)
    pd.testing.assert_frame_equal(first, second)
