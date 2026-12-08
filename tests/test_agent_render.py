from io import StringIO
from pathlib import Path

from rich.console import Console

from mlops_longterm_stock_prediction.agent.render import Renderer
from mlops_longterm_stock_prediction.agent.trace import read_trace

FIXTURE = Path(__file__).parent / "fixtures" / "agent_trace.jsonl"


def test_renderer_prints_every_event_kind_of_a_fixture_trace():
    events = read_trace(FIXTURE)
    buffer = StringIO()
    render = Renderer(Console(file=buffer, width=200, color_system=None))
    for event in events:
        render(event)
    text = buffer.getvalue()

    assert {e["event"] for e in events} == {
        "start",
        "llm",
        "tool",
        "duplicate_call",
        "blocked_tool",
        "nudge",
        "stop",
    }
    assert "get_features(ticker=JPM)" in text
    assert "predict(JPM, 2026-11-30, 2 features)" in text
    assert "ERROR transient: 503 injected fault [injected]" in text
    assert "q0.1 -0.167  q0.5 +0.000  q0.9 +0.179" in text
    assert "FEATURES DIFFER: ret_3m" in text
    assert "JPM-2025-1A-001 0.61" in text
    assert "DUPLICATE retrieve" in text and "BLOCKED send_email" in text
    assert "risk [factors]" in text and "Here [red] is text" in text
    assert "STOP budget_exhausted | 6 steps | 10,690 tokens | $0.0057" in text
    assert "unknown citations (never retrieved): JPM-2025-1A-099" in text
