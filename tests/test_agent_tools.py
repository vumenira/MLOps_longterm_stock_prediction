import json
from pathlib import Path

import pandas as pd
import pytest
import requests

from mlops_longterm_stock_prediction.agent.config import load_agent_config
from mlops_longterm_stock_prediction.agent.tools import (
    Tools,
    parse_faults,
    tool_schemas,
)
from mlops_longterm_stock_prediction.features.build import FEATURES

EXAMPLE = json.loads(Path("deploy/examples/predict.json").read_text())["rows"][1]
MODEL = {"name": "excess_return_quantiles", "version": "1", "alias": "champion"}
QUANTILES = {
    "q0.1": -0.167,
    "q0.25": -0.089,
    "q0.5": 0.0,
    "q0.75": 0.09,
    "q0.9": 0.179,
}


class FakeResponse:
    def __init__(self, status: int, body: dict):
        self.status_code, self.body = status, body
        self.text = json.dumps(body)

    def json(self):
        return self.body


class FakeHttp:
    def __init__(self, reply=None, raises=None):
        self.reply, self.raises, self.calls = reply, raises, []

    def post(self, url, json, timeout):
        self.calls.append({"url": url, "json": json, "timeout": timeout})
        if self.raises:
            raise self.raises
        return self.reply


@pytest.fixture
def config(tmp_path):
    config = load_agent_config()
    config["tools"]["features_dir"] = str(tmp_path)
    row = {"ticker": "JPM", "as_of": EXAMPLE["as_of"], **EXAMPLE["features"]}
    pd.DataFrame([row]).to_parquet(tmp_path / "features.parquet", index=False)
    (tmp_path / "features.json").write_text(
        json.dumps({"exported_at": "2026-12-08", "data_version": "t.features@v10"})
    )
    return config


def predict_reply():
    return FakeResponse(
        200,
        {
            "model": MODEL,
            "predictions": [{"ticker": "JPM", "as_of": "2026-11-30", **QUANTILES}],
        },
    )


def call_predict(tools, features=None):
    return tools.call(
        "predict",
        {
            "ticker": "JPM",
            "as_of": EXAMPLE["as_of"],
            "features": features or EXAMPLE["features"],
        },
    )


@pytest.mark.parametrize(
    "http",
    [
        FakeHttp(FakeResponse(503, {"detail": "service not ready: loading"})),
        FakeHttp(raises=requests.Timeout("slow")),
        FakeHttp(raises=requests.ConnectionError("refused")),
    ],
)
def test_5xx_timeout_and_unreachable_are_transient(config, http):
    out = call_predict(Tools(config, http=http))

    assert out["error"]["kind"] == "transient"
    assert "ml-service" in out["error"]["message"]
    assert http.calls[0]["timeout"] == 10


def test_422_is_permanent_with_the_service_message(config):
    http = FakeHttp(FakeResponse(422, {"detail": "field required: ret_12m"}))
    out = call_predict(Tools(config, http=http))

    assert out["error"] == {
        "kind": "permanent",
        "message": "ml-service 422: field required: ret_12m",
    }


def test_retrieve_timeout_is_30s_and_returns_chunks(config):
    chunk = {"chunk_id": "JNJ-2025-1A-001", "section": "1A", "score": 0.7, "text": "t"}
    http = FakeHttp(
        FakeResponse(200, {"ticker": "JNJ", "index_sha": "abc", "chunks": [chunk]})
    )
    out = Tools(config, http=http).call("retrieve", {"ticker": "jnj", "query": "q"})

    assert out["result"]["chunks"] == [chunk]
    assert http.calls[0]["timeout"] == 30
    assert http.calls[0]["json"] == {"ticker": "JNJ", "query": "q"}


def test_unknown_ticker_is_permanent(config):
    out = Tools(config, http=FakeHttp()).call("get_features", {"ticker": "ZZZ"})

    assert out["error"]["kind"] == "permanent"
    assert "ZZZ" in out["error"]["message"] and "1 tickers" in out["error"]["message"]


def test_get_features_returns_row_and_snapshot_version(config):
    out = Tools(config, http=FakeHttp()).call("get_features", {"ticker": "JPM"})[
        "result"
    ]

    assert out["as_of"] == "2026-11-30"
    assert out["features"] == EXAMPLE["features"]
    assert out["data_version"] == "t.features@v10"


def test_missing_snapshot_says_make_export_features(config, tmp_path):
    (tmp_path / "features.parquet").unlink()
    out = Tools(config, http=FakeHttp()).call("get_features", {"ticker": "JPM"})

    assert out["error"]["kind"] == "permanent"
    assert "make export-features" in out["error"]["message"]


def test_injected_fault_makes_no_http_call(config):
    http = FakeHttp(predict_reply())
    out = call_predict(Tools(config, parse_faults(["predict:transient"]), http=http))

    assert out["error"] == {
        "kind": "transient",
        "message": "503 injected fault",
        "injected": True,
    }
    assert http.calls == []


def test_predict_flags_one_differing_feature(config):
    tools = Tools(config, http=FakeHttp(predict_reply()))
    exact = call_predict(tools)["result"]
    changed = call_predict(tools, {**EXAMPLE["features"], "ret_1m": -0.06})["result"]

    assert exact["features_match_snapshot"] is True
    assert exact["quantiles"] == QUANTILES and exact["model"]["alias"] == "champion"
    assert changed["features_match_snapshot"] is False
    assert changed["mismatched_features"] == ["ret_1m"]


def test_bad_arguments_are_permanent(config):
    out = Tools(config, http=FakeHttp()).call("predict", {"ticker": "JPM"})

    assert out["error"]["kind"] == "permanent"


def test_predict_schema_lists_every_feature():
    (predict,) = tool_schemas(["predict"])
    features = predict["function"]["parameters"]["properties"]["features"]

    assert features["required"] == FEATURES


def test_bad_fault_spec_is_rejected():
    with pytest.raises(ValueError):
        parse_faults(["promote_model:transient"])
