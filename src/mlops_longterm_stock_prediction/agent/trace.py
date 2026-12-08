import json
import secrets
from datetime import UTC, datetime
from pathlib import Path

PREVIEW_CHARS = 200
COST_NOTE = "list-price shadow cost; Free Edition is not billed (actual_cost_usd 0)"


def new_run_id() -> str:
    return f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{secrets.token_hex(3)}"


def model_prices(rag_config: dict, model: str) -> dict:
    table = rag_config["llm"]["prices_usd_per_million_tokens"]
    return {
        "input": table[model]["input"],
        "output": table[model]["output"],
        "source": table["source"],
        "checked": table["checked"],
    }


def cost_usd(tokens_in: int, tokens_out: int, prices: dict) -> float:
    return round((tokens_in * prices["input"] + tokens_out * prices["output"]) / 1e6, 8)


def summarize_result(name: str, output: dict) -> dict:
    if "result" not in output or name != "retrieve":
        return output
    result = output["result"]
    return {
        "result": {
            **{k: v for k, v in result.items() if k != "chunks"},
            "chunks": [
                {
                    "chunk_id": chunk["chunk_id"],
                    "section": chunk["section"],
                    "score": chunk["score"],
                    "preview": chunk["text"][:PREVIEW_CHARS],
                }
                for chunk in result["chunks"]
            ],
        }
    }


def start_event(
    run_id: str,
    task: str,
    config: dict,
    temperature: float,
    prices: dict,
    commit: str,
    prompt_sha: str,
    config_sha: str,
    faults: dict,
) -> dict:
    return {
        "event": "start",
        "run_id": run_id,
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
        "task": task,
        "model": config["model"],
        "temperature": temperature,
        "max_steps": config["max_steps"],
        "max_tools_per_turn": config["max_tools_per_turn"],
        "allowlist": list(config["allowlist"]),
        "commit": commit,
        "prompt_sha": {"agent_system": prompt_sha[:12]},
        "agent_config_sha": config_sha,
        "faults": faults,
        "prices_usd_per_million_tokens": {
            "input": prices["input"],
            "output": prices["output"],
        },
        "price_source": prices["source"],
        "actual_cost_usd": 0,
        "cost_note": COST_NOTE,
    }


def llm_event(
    step: int,
    tokens_in: int,
    tokens_out: int,
    latency_s: float,
    prices: dict,
    tool_calls: list[dict],
    content: str,
    attempts: int,
) -> dict:
    return {
        "event": "llm",
        "step": step,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "latency_s": round(latency_s, 3),
        "cost_usd": cost_usd(tokens_in, tokens_out, prices),
        "attempts": attempts,
        "tool_calls": tool_calls,
        "content": content,
    }


def tool_event(
    step: int, name: str, arguments: dict, output: dict, latency_s: float
) -> dict:
    return {
        "event": "tool",
        "step": step,
        "name": name,
        "arguments": arguments,
        **summarize_result(name, output),
        "latency_s": round(latency_s, 3),
    }


def blocked_tool_event(step: int, name: str, arguments) -> dict:
    return {"event": "blocked_tool", "step": step, "name": name, "arguments": arguments}


def duplicate_call_event(step: int, name: str, arguments: dict, repeat: int) -> dict:
    return {
        "event": "duplicate_call",
        "step": step,
        "name": name,
        "arguments": arguments,
        "repeat": repeat,
    }


def nudge_event(step: int, reason: str) -> dict:
    return {"event": "nudge", "step": step, "reason": reason}


def stop_event(
    stop_reason: str,
    final: dict | None,
    unknown_citations: list[str],
    steps: int,
    tokens_in: int,
    tokens_out: int,
    latency_s: float,
    cost: float,
    last_error: dict | None,
    message: str | None = None,
) -> dict:
    final = final or {}
    return {
        "event": "stop",
        "stop_reason": stop_reason,
        "status": final.get("status"),
        "answer": final.get("answer"),
        "cited_chunks": final.get("cited_chunks", []),
        "unknown_citations": unknown_citations,
        "message": message,
        "last_error": last_error,
        "steps": steps,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "latency_s": round(latency_s, 3),
        "cost_usd": round(cost, 8),
        "actual_cost_usd": 0,
    }


class TraceWriter:
    """Appends one JSON line per event and flushes it, so an interrupted run
    keeps every event written before the interruption."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("a")

    def write(self, event: dict) -> None:
        self._file.write(json.dumps(event, default=str) + "\n")
        self._file.flush()

    def close(self) -> None:
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def read_trace(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]
