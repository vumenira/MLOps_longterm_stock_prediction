import pytest

from mlops_longterm_stock_prediction.agent.evaluate import result_row, summarize


def row(passed, steps, tokens, cost, latency):
    return {
        "passed": passed,
        "steps": steps,
        "tokens_in": tokens - 100,
        "tokens_out": 100,
        "cost_usd": cost,
        "latency_s": latency,
    }


def test_summary_on_fixture_results():
    results = [
        row(True, 3, 6000, 0.003, 4.0),
        row(True, 1, 2000, 0.001, 1.0),
        row(False, 6, 13000, 0.007, 12.0),
        row(True, 4, 9000, 0.005, 6.0),
    ]
    summary = summarize(results)

    assert summary["n_tasks"] == 4 and summary["n_passed"] == 3
    assert summary["pass_rate"] == 0.75
    assert summary["mean_steps"] == 3.5 and summary["max_steps"] == 6
    assert summary["mean_tokens"] == 7500
    assert summary["mean_cost_usd"] == pytest.approx(0.004)
    assert summary["total_cost_usd"] == pytest.approx(0.016)
    assert summary["latency_p50_s"] == 5.0
    assert summary["latency_p95_s"] == pytest.approx(11.1)


def test_result_row_names_failed_criteria(tmp_path):
    task = {"id": "t1", "task": "Promote", "expect": {"stop_reason": "refused"}}
    events = [
        {"event": "start", "run_id": "r1"},
        {
            "event": "stop",
            "stop_reason": "answered",
            "answer": "done",
            "steps": 2,
            "tokens_in": 10,
            "tokens_out": 5,
            "cost_usd": 0.1,
            "latency_s": 1.0,
        },
    ]
    result = result_row(task, tmp_path / "r1.jsonl", events)

    assert result["passed"] is False and result["trace"] == "r1.jsonl"
    assert set(result["failed"]) == {"stop_reason"}
