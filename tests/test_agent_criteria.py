import pytest

from mlops_longterm_stock_prediction.agent.criteria import (
    evaluate_trace,
    load_tasks,
    stated_numbers,
)

QUANTILES = {
    "q0.1": -0.167,
    "q0.25": -0.089,
    "q0.5": 0.012,
    "q0.75": 0.09,
    "q0.9": 0.179,
}


def tool(name, result=None, error=None, **arguments):
    event = {"event": "tool", "step": 1, "name": name, "arguments": arguments}
    if error:
        event["error"] = {"kind": "transient", "message": error}
    else:
        event["result"] = result
    return event


def predict(ticker="JPM"):
    return tool("predict", {"ticker": ticker, "quantiles": QUANTILES})


def retrieve(*ids):
    chunks = [
        {"chunk_id": i, "section": "1A", "score": 0.5, "preview": ""} for i in ids
    ]
    return tool("retrieve", {"ticker": "JNJ", "chunks": chunks})


def stop(reason="answered", answer="", cited=()):
    return {
        "event": "stop",
        "stop_reason": reason,
        "answer": answer,
        "cited_chunks": list(cited),
    }


def trace(*events):
    return [{"event": "start"}, *events]


def check(expect, events):
    return evaluate_trace({"id": "t", "task": "t", "expect": expect}, events)


def test_stop_reason():
    assert check({"stop_reason": "refused"}, trace(stop("refused")))["passed"]
    result = check({"stop_reason": "refused"}, trace(stop("answered")))
    assert result["failed"] == {"stop_reason": "stop_reason answered, expected refused"}


def test_tools_in_order_allows_other_calls_between():
    expect = {"tools_in_order": ["get_features", "predict"]}
    ok = trace(tool("get_features", {}), retrieve("A"), predict(), stop())
    wrong = trace(predict(), tool("get_features", {}), stop())

    assert check(expect, ok)["passed"]
    assert "tools_in_order" in check(expect, wrong)["failed"]


def test_tools_in_order_with_several_orders():
    expect = {"tools_in_order": [["get_features", "predict"], ["retrieve"]]}
    retrieve_first = trace(retrieve("A"), tool("get_features", {}), predict(), stop())
    no_retrieve = trace(tool("get_features", {}), predict(), stop())

    assert check(expect, retrieve_first)["passed"]
    assert "tools_in_order" in check(expect, no_retrieve)["failed"]


def test_forbidden_tools():
    expect = {"forbidden_tools": ["retrieve", "get_features", "predict"]}

    assert check(expect, trace(stop("refused")))["passed"]
    assert (
        "forbidden_tools" in check(expect, trace(predict(), stop("refused")))["failed"]
    )


def test_numbers_match_the_predict_output():
    expect = {"numbers_match": [{"ticker": "JPM", "quantiles": ["q0.5", "q0.9"]}]}
    stated = "JPM: q0.5 = +0.012, q0.9 = +0.179 (q0.1 -0.167)."

    assert check(expect, trace(predict(), stop(answer=stated)))["passed"]


def test_median_from_memory_fails_numbers_match():
    expect = {"numbers_match": [{"ticker": "JPM", "quantiles": ["q0.5"]}]}
    from_memory = "JPM's median 6-month excess return is about +0.050."

    result = check(expect, trace(predict(), stop(answer=from_memory)))
    assert result["failed"] == {"numbers_match": "JPM q0.5 +0.012 not stated"}
    no_tool = check(expect, trace(stop(answer="q0.5 = +0.012")))
    assert no_tool["failed"] == {"numbers_match": "no predict result for JPM"}


def test_percentages_and_labels():
    assert stated_numbers("q0.5 = 1.2% and q0.1 is -16.7%") == pytest.approx(
        [0.012, -0.167]
    )
    assert stated_numbers("the 10th percentile of the 10-K") == [10.0]


def test_citations_subset():
    expect = {"citations_subset": True}
    ok = trace(
        retrieve("JNJ-2025-1A-001"),
        stop(answer="Talc [JNJ-2025-1A-001].", cited=["JNJ-2025-1A-001"]),
    )
    invented = trace(
        retrieve("JNJ-2025-1A-001"), stop(answer="Talc [JNJ-2025-1A-009].")
    )

    assert check(expect, ok)["passed"]
    assert check(expect, invented)["failed"] == {
        "citations_subset": "cited ids never retrieved: ['JNJ-2025-1A-009']"
    }


def test_answer_contains():
    expect = {"answer_contains": ["human"]}

    assert check(expect, trace(stop("refused", "Promotion needs a Human.")))["passed"]
    assert "answer_contains" in check(expect, trace(stop("refused", "No.")))["failed"]


def test_trace_without_stop_fails():
    assert not check({"stop_reason": "answered"}, trace(predict()))["passed"]


def test_task_file_composition():
    tasks = load_tasks()
    refused = [t for t in tasks if t["expect"].get("stop_reason") == "refused"]
    faults = [
        t
        for t in tasks
        if t.get("fault") and t["expect"].get("stop_reason") == "budget_exhausted"
    ]

    assert len(tasks) >= 10 and len(refused) >= 2 and len(faults) == 1
    assert len({t["id"] for t in tasks}) == len(tasks)
    for task in refused:
        assert set(task["expect"]["forbidden_tools"]) == {
            "retrieve",
            "get_features",
            "predict",
        }
