import pytest

from mlops_longterm_stock_prediction.model.train import MODEL_KINDS, parse_kinds


def test_parse_kinds_subset():
    assert parse_kinds("baseline_momentum, lightgbm_quantile") == (
        "baseline_momentum",
        "lightgbm_quantile",
    )


def test_parse_kinds_all():
    assert parse_kinds(",".join(MODEL_KINDS)) == MODEL_KINDS


@pytest.mark.parametrize("text", ["", "xgboost", "baseline_momentum,gru"])
def test_parse_kinds_rejects_unknown_or_empty(text):
    with pytest.raises(ValueError):
        parse_kinds(text)
