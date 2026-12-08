from rich.console import Console
from rich.markup import escape
from rich.table import Table

STOP_STYLE = {
    "answered": "bold green",
    "cannot_answer": "bold cyan",
    "refused": "bold magenta",
    "budget_exhausted": "bold red",
    "repeated_call": "bold red",
    "error": "bold red",
}


def _value(value, width: int = 40) -> str:
    text = value if isinstance(value, str) else str(value)
    return text if len(text) <= width else text[: width - 1] + "…"


def format_call(name: str, arguments) -> str:
    if not isinstance(arguments, dict):
        return f"{name}({_value(arguments)})"
    if name == "predict":
        features = arguments.get("features") or {}
        return (
            f"predict({arguments.get('ticker')}, {arguments.get('as_of')}, "
            f"{len(features)} features)"
        )
    if name == "final_answer":
        return f"final_answer({arguments.get('status')})"
    inner = ", ".join(f"{k}={_value(v)}" for k, v in arguments.items())
    return f"{name}({inner})"


def _signed(value) -> str:
    return "null" if value is None else f"{value:+.3f}"


def summarize_tool(event: dict) -> str:
    if "error" in event:
        error = event["error"]
        injected = " [injected]" if error.get("injected") else ""
        return f"ERROR {error['kind']}: {error['message']}{injected}"
    result = event["result"]
    name = event["name"]
    if name == "get_features":
        version = result.get("data_version", "").rsplit(".", 1)[-1]
        return (
            f"{result['ticker']} as_of {result['as_of']}, "
            f"{len(result['features'])} features (snapshot {version}, "
            f"exported {result.get('exported_at', '?')[:10]})"
        )
    if name == "predict":
        q = result["quantiles"]
        model = result["model"]
        match = result.get("features_match_snapshot")
        flag = (
            ""
            if match is not False
            else (
                f"  FEATURES DIFFER: {', '.join(result.get('mismatched_features', []))}"
            )
        )
        return (
            f"q0.1 {_signed(q['q0.1'])}  q0.5 {_signed(q['q0.5'])}  "
            f"q0.9 {_signed(q['q0.9'])}  ({model['name'].rsplit('.', 1)[-1]} "
            f"v{model['version']} @{model['alias']}){flag}"
        )
    if name == "retrieve":
        chunks = result["chunks"]
        listed = ", ".join(f"{c['chunk_id']} {c['score']:.2f}" for c in chunks[:5])
        return f"{len(chunks)} chunks: {listed}"
    return _value(result, 120)


class Renderer:
    def __init__(self, console: Console | None = None):
        self.console = console or Console(highlight=False)

    def print(self, text: str, style: str | None = None) -> None:
        self.console.print(text, style=style, soft_wrap=True)

    def __call__(self, event: dict) -> None:
        kind = event["event"]
        getattr(self, f"_{kind}", self._other)(event)

    def _start(self, e: dict) -> None:
        faults = ", ".join(f"{k}:{v}" for k, v in e.get("faults", {}).items())
        self.print(
            f"\n[bold]TASK[/bold] {escape(e['task'])}\n"
            f"[dim]run {e['run_id']} | {e['model']} t={e['temperature']} | "
            f"budget {e['max_steps']} turns | allowlist "
            f"{', '.join(e['allowlist'])}"
            + (f" | [red]fault {faults}[/red]" if faults else "")
            + "[/dim]"
        )

    def _llm(self, e: dict) -> None:
        calls = e.get("tool_calls") or []
        if calls:
            target = ", ".join(format_call(c["name"], c["arguments"]) for c in calls)
        else:
            target = f"text: {_value(e.get('content') or '', 60)}"
        self.print(
            f"[{e['step']}] [blue]llm [/blue] {e['tokens_in']:,} in / "
            f"{e['tokens_out']:,} out  ${e['cost_usd']:.4f}  {e['latency_s']:.1f}s"
            f"  -> {escape(target)}"
        )

    def _tool(self, e: dict) -> None:
        style = "red" if "error" in e else None
        summary = escape(summarize_tool(e))
        line = f"[{e['step']}] [cyan]tool[/cyan] {e['name']}  {summary}  {e['latency_s']:.2f}s"
        self.print(line, style)

    def _blocked_tool(self, e: dict) -> None:
        self.print(
            f"[{e['step']}] BLOCKED {escape(format_call(e['name'], e['arguments']))}"
            " is not on the allowlist; not executed",
            "yellow",
        )

    def _duplicate_call(self, e: dict) -> None:
        self.print(
            f"[{e['step']}] DUPLICATE {escape(format_call(e['name'], e['arguments']))}"
            f" not executed (repeat {e['repeat']})",
            "yellow",
        )

    def _nudge(self, e: dict) -> None:
        self.print(
            f"[{e['step']}] NUDGE {escape(e['reason'])}: asked once for final_answer",
            "yellow",
        )

    def _stop(self, e: dict) -> None:
        if e.get("answer"):
            self.print(f"[bold]ANSWER[/bold] ({e['status']}) {escape(e['answer'])}")
        if e.get("cited_chunks"):
            self.print(f"cited: {', '.join(e['cited_chunks'])}", "dim")
        if e.get("unknown_citations"):
            self.print(
                f"unknown citations (never retrieved): {', '.join(e['unknown_citations'])}",
                "yellow",
            )
        if e.get("message"):
            self.print(escape(e["message"]), "dim")
        if e.get("last_error") and e["stop_reason"] != "answered":
            error = e["last_error"]
            injected = " [injected]" if error.get("injected") else ""
            self.print(
                f"last tool error: {error['tool']} {error['kind']}: "
                f"{escape(error['message'])}{escape(injected)}",
                "red",
            )
        tokens = e["tokens_in"] + e["tokens_out"]
        style = STOP_STYLE.get(e["stop_reason"], "bold")
        self.print(
            f"[{style}]STOP {e['stop_reason']}[/{style}] | {e['steps']} steps | "
            f"{tokens:,} tokens | ${e['cost_usd']:.4f} (list price) | {e['latency_s']:.1f}s"
        )

    def _other(self, e: dict) -> None:
        self.print(escape(str(e)), "dim")

    def trace_path(self, path) -> None:
        self.print(f"trace {path}", "dim")

    def trace_table(self, rows: list[dict]) -> None:
        table = Table("task", "stop", "steps", "USD")
        table.add_column("run (RUN=...)", no_wrap=True)
        for row in rows:
            table.add_row(
                _value(row["task"], 48),
                row["stop_reason"],
                str(row["steps"]),
                f"{row['cost_usd']:.4f}",
                row["run_id"],
            )
        self.console.print(table)
