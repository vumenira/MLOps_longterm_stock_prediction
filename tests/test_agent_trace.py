import json

import pytest

from mlops_longterm_stock_prediction.agent.trace import (
    TraceWriter,
    cost_usd,
    llm_event,
    model_prices,
    read_trace,
    stop_event,
    tool_event,
)
from mlops_longterm_stock_prediction.rag.config import load_rag_config

PRICES = model_prices(load_rag_config(), "databricks-meta-llama-3-3-70b-instruct")


def test_trace_parses_line_by_line_and_ends_in_stop(tmp_path):
    path = tmp_path / "run.jsonl"
    with TraceWriter(path) as trace:
        trace.write({"event": "start", "run_id": "r"})
        trace.write(llm_event(1, 2000, 100, 1.2, PRICES, [], "hi", 1))
        trace.write(stop_event("answered", None, [], 1, 2000, 100, 1.2, 0.00115, None))

    lines = path.read_text().splitlines()
    assert [json.loads(line)["event"] for line in lines] == ["start", "llm", "stop"]
    assert read_trace(path)[-1]["stop_reason"] == "answered"


def test_llama_turn_cost():
    assert cost_usd(2000, 100, PRICES) == pytest.approx(0.00115)
    event = llm_event(1, 2000, 100, 1.0, PRICES, [], "", 1)
    assert event["cost_usd"] == pytest.approx(0.00115)
    assert PRICES["source"].startswith("https://")


def test_retrieve_event_holds_previews_not_texts():
    chunks = [
        {
            "chunk_id": f"JNJ-2025-1A-00{i}",
            "section": "1A",
            "score": 0.5,
            "text": "x" * 900,
        }
        for i in range(5)
    ]
    output = {"result": {"ticker": "JNJ", "index_sha": "abc", "chunks": chunks}}
    event = tool_event(1, "retrieve", {"ticker": "JNJ", "query": "q"}, output, 0.1)

    listed = event["result"]["chunks"]
    assert len(listed) == 5
    assert all(len(c["preview"]) == 200 and "text" not in c for c in listed)
    assert len(output["result"]["chunks"][0]["text"]) == 900


def test_writer_closed_mid_run_keeps_earlier_lines(tmp_path):
    path = tmp_path / "run.jsonl"
    trace = TraceWriter(path)
    trace.write({"event": "start"})
    trace.write(tool_event(1, "get_features", {"ticker": "JPM"}, {"result": {}}, 0.01))

    assert [e["event"] for e in read_trace(path)] == ["start", "tool"]
    trace.close()
    assert len(read_trace(path)) == 2
