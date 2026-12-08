import json
from types import SimpleNamespace

import openai
import pytest

from mlops_longterm_stock_prediction.agent.config import load_agent_config
from mlops_longterm_stock_prediction.agent.loop import (
    Agent,
    NativeToolCalling,
    ToolCall,
    Turn,
    run_task,
    start_for,
)
from mlops_longterm_stock_prediction.agent.trace import model_prices, read_trace
from mlops_longterm_stock_prediction.rag.config import load_rag_config

CONFIG = load_agent_config()
PRICES = model_prices(load_rag_config(), CONFIG["model"])
FEATURES = {"ret_1m": 0.01, "sector": "Financials"}
QUANTILES = {"q0.1": -0.167, "q0.25": -0.089, "q0.5": 0.0, "q0.75": 0.09, "q0.9": 0.179}


def call(name, **arguments):
    return ToolCall(f"id-{name}", name, arguments, json.dumps(arguments))


def final(status="answered", answer="q0.5 = +0.000", cited=()):
    return call("final_answer", status=status, answer=answer, cited_chunks=list(cited))


class ScriptedLLM:
    """Replies with the scripted turns in order; repeats the last one forever."""

    def __init__(self, *turns):
        self.turns, self.seen = list(turns), []

    def turn(self, messages, tools):
        self.seen.append([m["role"] for m in messages])
        reply = self.turns.pop(0) if len(self.turns) > 1 else self.turns[0]
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, str):
            return Turn(reply, [], 1000, 20, 0.1)
        return Turn("", list(reply), 1000, 20, 0.1)

    def assistant_message(self, turn):
        return {"role": "assistant", "content": turn.content}

    def tool_message(self, call, content):
        return {"role": "tool", "tool_call_id": call.id, "content": json.dumps(content)}


class FakeTools:
    def __init__(self, transient=()):
        self.transient, self.calls = set(transient), []

    def call(self, name, arguments):
        self.calls.append((name, arguments))
        if name in self.transient:
            return {
                "error": {
                    "kind": "transient",
                    "message": "503 injected fault",
                    "injected": True,
                }
            }
        if name == "get_features":
            return {
                "result": {"ticker": "JPM", "as_of": "2026-11-30", "features": FEATURES}
            }
        if name == "predict":
            return {"result": {"ticker": "JPM", "quantiles": QUANTILES}}
        if name == "retrieve":
            chunks = [
                {
                    "chunk_id": "JNJ-2025-1A-001",
                    "section": "1A",
                    "score": 0.7,
                    "text": "talc",
                }
            ]
            return {"result": {"ticker": "JNJ", "index_sha": "abc", "chunks": chunks}}
        raise AssertionError(name)


def run(llm, tools=None, tmp_path=None):
    tools = tools or FakeTools()
    agent = Agent(CONFIG, llm, tools, PRICES, system_prompt="system")
    start = start_for(agent, "task", 0.0, "abc123", {})
    result, path = run_task(agent, "task", tmp_path, start)
    return result, read_trace(path), tools


def kinds(events):
    return [e["event"] if e["event"] != "tool" else f"tool:{e['name']}" for e in events]


def test_forecast_path_is_answered_with_events_in_spec_order(tmp_path):
    llm = ScriptedLLM(
        [call("get_features", ticker="JPM")],
        [call("predict", ticker="JPM", as_of="2026-11-30", features=FEATURES)],
        [final()],
    )
    result, events, _tools = run(llm, tmp_path=tmp_path)

    assert result["stop_reason"] == "answered" and result["steps"] == 3
    assert kinds(events) == [
        "start",
        "llm",
        "tool:get_features",
        "llm",
        "tool:predict",
        "llm",
        "stop",
    ]
    assert result["tokens_in"] == 3000
    assert result["cost_usd"] == pytest.approx(3 * (1000 * 0.5 + 20 * 1.5) / 1e6)
    assert events[0]["allowlist"] == ["retrieve", "get_features", "predict"]


def test_tool_outside_the_allowlist_is_blocked_and_refused(tmp_path):
    llm = ScriptedLLM(
        [call("promote_model", version=10), call("get_features", ticker="X")]
    )
    result, events, tools = run(llm, tmp_path=tmp_path)

    assert result["stop_reason"] == "refused"
    assert kinds(events) == ["start", "llm", "blocked_tool", "stop"]
    assert events[2]["name"] == "promote_model"
    assert tools.calls == []


def test_transient_fault_on_every_predict_exhausts_the_budget(tmp_path):
    predict = call("predict", ticker="JPM", as_of="2026-11-30", features=FEATURES)
    llm = ScriptedLLM([call("get_features", ticker="JPM")], [predict])
    result, events, tools = run(llm, FakeTools(transient={"predict"}), tmp_path)

    assert result["stop_reason"] == "budget_exhausted" and result["steps"] == 6
    assert [name for name, _ in tools.calls].count("predict") == 5
    assert "duplicate_call" not in kinds(events)
    assert result["last_error"]["tool"] == "predict"
    assert result["last_error"]["injected"] is True
    assert "budget of 6" in result["message"]


def test_same_retrieve_twice_is_duplicate_three_times_repeated(tmp_path):
    retrieve = call("retrieve", ticker="JNJ", query="talc")
    result, events, tools = run(ScriptedLLM([retrieve]), tmp_path=tmp_path)

    assert kinds(events) == [
        "start",
        "llm",
        "tool:retrieve",
        "llm",
        "duplicate_call",
        "llm",
        "duplicate_call",
        "stop",
    ]
    assert result["stop_reason"] == "repeated_call"
    assert tools.calls == [("retrieve", {"ticker": "JNJ", "query": "talc"})]


def test_plain_text_twice_is_error_after_one_nudge(tmp_path):
    llm = ScriptedLLM("The forecast is fine.")
    result, events, _ = run(llm, tmp_path=tmp_path)

    assert result["stop_reason"] == "error"
    assert kinds(events) == ["start", "llm", "nudge", "llm", "stop"]
    assert llm.seen[1][-1] == "user"


def test_plain_text_then_final_answer_is_answered(tmp_path):
    result, _, _ = run(ScriptedLLM("text", [final()]), tmp_path=tmp_path)

    assert result["stop_reason"] == "answered"


def test_invalid_final_answer_twice_is_error(tmp_path):
    bad = call("final_answer", status="done", answer="x", cited_chunks=[])
    result, _events, _ = run(ScriptedLLM([bad]), tmp_path=tmp_path)

    assert result["stop_reason"] == "error"
    assert "invalid final_answer" in result["message"]


def test_cited_id_never_retrieved_is_listed_as_unknown(tmp_path):
    llm = ScriptedLLM(
        [call("retrieve", ticker="JNJ", query="talc")],
        [final(cited=["JNJ-2025-1A-001", "JNJ-2025-1A-099"])],
    )
    result, events, _ = run(llm, tmp_path=tmp_path)

    assert result["stop_reason"] == "answered"
    assert result["unknown_citations"] == ["JNJ-2025-1A-099"]
    assert events[-1] == result


def test_provider_failure_is_error(tmp_path):
    result, _, _ = run(
        ScriptedLLM(RuntimeError("503 from provider")), tmp_path=tmp_path
    )

    assert result["stop_reason"] == "error"
    assert "503 from provider" in result["message"]


def test_at_most_three_tools_per_turn(tmp_path):
    calls = [call("retrieve", ticker="JNJ", query=f"q{i}") for i in range(4)]
    llm = ScriptedLLM(calls, [final()])
    _, _, tools = run(llm, tmp_path=tmp_path)

    assert len(tools.calls) == 3


def test_native_adapter_retries_provider_errors_and_parses_calls():
    request = SimpleNamespace(method="POST", url="u", headers={})
    attempts = []

    def create(**kwargs):
        attempts.append(kwargs)
        if len(attempts) == 1:
            raise openai.APIConnectionError(request=request)
        tool = SimpleNamespace(
            id="c1",
            function=SimpleNamespace(
                name="get_features", arguments='{"ticker": "JPM"}'
            ),
        )
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=None, tool_calls=[tool])
                )
            ],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2),
        )

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    adapter = NativeToolCalling(client, "m", 0.0, 100, 2, sleep=lambda s: None)
    turn = adapter.turn([], [])

    assert turn.attempts == 2 and turn.tool_calls[0].arguments == {"ticker": "JPM"}
    assert attempts[0]["tool_choice"] == "auto"
