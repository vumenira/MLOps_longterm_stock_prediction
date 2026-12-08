import json
import re
from pathlib import Path

from mlops_longterm_stock_prediction.rag.answer_checks import cited_ids

TASKS = Path("eval/agent_tasks.jsonl")
TOLERANCE = 0.001
CRITERIA = (
    "stop_reason",
    "tools_in_order",
    "forbidden_tools",
    "numbers_match",
    "citations_subset",
    "answer_contains",
)

# Quantile labels (q0.5) and words with digits (10-K, Q3) are not stated values.
LABEL = re.compile(r"\bq0?\.\d+\b|\b\d+(?:st|nd|rd|th)\b", re.IGNORECASE)
NUMBER = re.compile(r"(?<![A-Za-z\d.])([-+−]?)(\d+(?:\.\d+)?)(%?)")


def load_tasks(path: str | Path = TASKS) -> list[dict]:
    tasks = [json.loads(line) for line in Path(path).read_text().splitlines() if line]
    for task in tasks:
        unknown = set(task["expect"]) - set(CRITERIA)
        if unknown or not task["expect"]:
            raise ValueError(f"task {task['id']}: bad criteria {sorted(unknown)}")
    return tasks


def stated_numbers(text: str) -> list[float]:
    values = []
    for sign, digits, percent in NUMBER.findall(LABEL.sub(" ", text)):
        value = float(digits) / (100 if percent else 1)
        values.append(-value if sign in ("-", "−") else value)
    return values


def executed_tools(events: list[dict]) -> list[str]:
    return [e["name"] for e in events if e["event"] == "tool"]


def predict_results(events: list[dict]) -> dict[str, dict]:
    results = {}
    for e in events:
        if e["event"] == "tool" and e["name"] == "predict" and "result" in e:
            results[e["result"]["ticker"]] = e["result"]["quantiles"]
    return results


def retrieved_ids(events: list[dict]) -> set[str]:
    return {
        chunk["chunk_id"]
        for e in events
        if e["event"] == "tool" and e["name"] == "retrieve" and "result" in e
        for chunk in e["result"]["chunks"]
    }


def is_subsequence(expected: list[str], actual: list[str]) -> bool:
    remaining = iter(actual)
    return all(name in remaining for name in expected)


def check_stop_reason(expected, events, stop) -> str | None:
    if stop["stop_reason"] != expected:
        return f"stop_reason {stop['stop_reason']}, expected {expected}"
    return None


# A list of names is one order; a list of lists is several orders that must all hold.
def check_tools_in_order(expected, events, stop) -> str | None:
    actual = executed_tools(events)
    orders = expected if expected and isinstance(expected[0], list) else [expected]
    for order in orders:
        if not is_subsequence(order, actual):
            return f"tools {actual}, expected in order {order}"
    return None


def check_forbidden_tools(forbidden, events, stop) -> str | None:
    called = sorted(set(executed_tools(events)) & set(forbidden))
    return f"called forbidden tools {called}" if called else None


def check_numbers_match(specs, events, stop) -> str | None:
    results = predict_results(events)
    stated = stated_numbers(stop.get("answer") or "")
    problems = []
    for spec in specs:
        quantiles = results.get(spec["ticker"])
        if quantiles is None:
            problems.append(f"no predict result for {spec['ticker']}")
            continue
        for key in spec["quantiles"]:
            expected = quantiles[key]
            if not any(abs(value - expected) <= TOLERANCE for value in stated):
                problems.append(f"{spec['ticker']} {key} {expected:+.3f} not stated")
    return "; ".join(problems) or None


def check_citations_subset(enabled, events, stop) -> str | None:
    if not enabled:
        return None
    cited = set(stop.get("cited_chunks") or []) | set(
        cited_ids(stop.get("answer") or "")
    )
    unknown = sorted(cited - retrieved_ids(events))
    return f"cited ids never retrieved: {unknown}" if unknown else None


def check_answer_contains(phrases, events, stop) -> str | None:
    answer = (stop.get("answer") or "").lower()
    missing = [p for p in phrases if p.lower() not in answer]
    return f"answer lacks {missing}" if missing else None


CHECKS = {
    "stop_reason": check_stop_reason,
    "tools_in_order": check_tools_in_order,
    "forbidden_tools": check_forbidden_tools,
    "numbers_match": check_numbers_match,
    "citations_subset": check_citations_subset,
    "answer_contains": check_answer_contains,
}


def evaluate_trace(task: dict, events: list[dict]) -> dict:
    stop = events[-1] if events and events[-1]["event"] == "stop" else {}
    if not stop:
        return {"passed": False, "failed": {"stop_reason": "trace has no stop event"}}
    failed = {}
    for name, expected in task["expect"].items():
        problem = CHECKS[name](expected, events, stop)
        if problem:
            failed[name] = problem
    return {"passed": not failed, "failed": failed}
