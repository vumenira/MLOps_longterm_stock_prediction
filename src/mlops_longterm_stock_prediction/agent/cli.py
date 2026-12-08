import argparse
import json
import subprocess
import time
from pathlib import Path

import requests

from mlops_longterm_stock_prediction.agent.config import (
    load_agent_config,
    resolve_temperature,
)
from mlops_longterm_stock_prediction.agent.loop import (
    Agent,
    NativeToolCalling,
    run_task,
    start_for,
)
from mlops_longterm_stock_prediction.agent.render import Renderer
from mlops_longterm_stock_prediction.agent.tools import Tools, parse_faults
from mlops_longterm_stock_prediction.agent.trace import model_prices, read_trace
from mlops_longterm_stock_prediction.rag.config import load_rag_config
from mlops_longterm_stock_prediction.rag.llm import make_client
from mlops_longterm_stock_prediction.rag.tracking import git_commit

ROOT = Path(__file__).resolve().parents[3]
INTERACTIVE_TRACES = Path(".cache/agent/traces")
DEMO_TRACES = Path("eval/agent_traces/demo")
TRACE_ROOTS = (INTERACTIVE_TRACES, Path("eval/agent_traces"))
READY_WAIT_S = 20


def build_agent(config: dict, temperature: float, faults: dict, client=None) -> Agent:
    rag = load_rag_config()
    client = client or make_client(rag["llm"]["base_url"])
    llm = NativeToolCalling(
        client,
        config["model"],
        temperature,
        config["max_tokens"],
        rag["llm"]["max_retries"],
    )
    return Agent(config, llm, Tools(config, faults), model_prices(rag, config["model"]))


def readiness(url: str) -> tuple[bool | None, str]:
    try:
        response = requests.get(f"{url}/health/ready", timeout=3)
    except requests.RequestException:
        return None, "not reachable"
    if response.status_code == 200:
        return True, "ready"
    try:
        reason = response.json().get("reason", response.text)
    except ValueError:
        reason = response.text
    return False, f"not ready: {reason}"


def ensure_services(config: dict, out: Renderer) -> bool:
    services = {
        "ml-service": config["tools"]["ml_url"],
        "llm-service": config["tools"]["llm_url"],
    }
    states = {name: readiness(url) for name, url in services.items()}
    if any(ok is None for ok, _ in states.values()):
        out.print(
            "a service is not reachable: starting port-forwards (scripts/cluster.sh forward)",
            "dim",
        )
        forward = subprocess.run(
            [str(ROOT / "scripts" / "cluster.sh"), "forward"],
            check=False,
            capture_output=True,
            text=True,
        )
        out.print((forward.stdout + forward.stderr).strip(), "dim")
    deadline = time.monotonic() + READY_WAIT_S
    while True:
        states = {name: readiness(url) for name, url in services.items()}
        if all(ok for ok, _ in states.values()) or time.monotonic() > deadline:
            break
        time.sleep(2)
    for name, (ok, reason) in states.items():
        style = "green" if ok else "red"
        out.print(f"{name} {services[name]}: {reason}", style)
    if not all(ok for ok, _ in states.values()):
        out.print(
            "bring the cluster up with `make up` (or check `kubectl -n stocks get pods`)",
            "red",
        )
        return False
    return True


def snapshot_line(config: dict) -> str:
    meta = Path(config["tools"]["features_dir"]) / "features.json"
    if not meta.exists():
        return (
            "feature snapshot missing: run `make export-features` (forecasts will fail)"
        )
    info = json.loads(meta.read_text())
    return (
        f"feature snapshot {info['data_version'].rsplit('.', 1)[-1]}, "
        f"as_of {info['max_as_of']}, exported {info['exported_at'][:10]}"
    )


def run_one(agent, task, temperature, faults, trace_dir, out: Renderer, commit) -> dict:
    start = start_for(agent, task, temperature, commit, faults)
    result, path = run_task(agent, task, trace_dir, start, emit=out)
    out.trace_path(path)
    return {**result, "trace": str(path)}


def cmd_run(args) -> int:
    config = load_agent_config()
    out = Renderer()
    temperature = resolve_temperature(config, args.temp or "serving")
    faults = parse_faults(args.fault)
    if not ensure_services(config, out):
        return 1
    out.print(snapshot_line(config), "dim")
    agent = build_agent(config, temperature, faults)
    commit = git_commit()
    if args.question:
        run_one(agent, args.question, temperature, faults, args.trace_dir, out, commit)
        return 0
    out.print("Ask about a stock (exit or Ctrl-D quits).", "bold")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if question.lower() in ("exit", "quit"):
            return 0
        if not question:
            continue
        try:
            run_one(agent, question, temperature, faults, args.trace_dir, out, commit)
        except KeyboardInterrupt:
            out.print("run interrupted; its trace keeps the steps so far", "yellow")


def cmd_demo(args) -> int:
    config = load_agent_config()
    out = Renderer()
    temperature = resolve_temperature(config, args.temp)
    if not ensure_services(config, out):
        return 1
    out.print(snapshot_line(config), "dim")
    commit = git_commit()
    client = make_client(load_rag_config()["llm"]["base_url"])
    reasons = []
    for item in config["demo"]:
        faults = parse_faults([item["fault"]] if item.get("fault") else [])
        agent = build_agent(config, temperature, faults, client)
        result = run_one(
            agent, item["task"], temperature, faults, args.trace_dir, out, commit
        )
        reasons.append(result["stop_reason"])
    out.print(f"\ndemo stop reasons: {', '.join(reasons)}", "bold")
    return 0


def find_trace(run: str) -> Path:
    path = Path(run)
    if path.exists():
        return path
    for root in TRACE_ROOTS:
        matches = sorted(root.rglob(f"{run}*.jsonl")) if root.exists() else []
        if matches:
            return matches[0]
    raise SystemExit(f"no trace {run!r} under {', '.join(map(str, TRACE_ROOTS))}")


def list_traces(limit: int = 20) -> list[dict]:
    paths = {p for root in TRACE_ROOTS if root.exists() for p in root.rglob("*.jsonl")}
    paths = [p for p in paths if p.name != "results.jsonl"]
    rows = []
    for path in sorted(paths, key=lambda p: p.stat().st_mtime, reverse=True)[:limit]:
        events = read_trace(path)
        start, stop = events[0], events[-1]
        rows.append(
            {
                "run_id": start.get("run_id", path.stem),
                "task": start.get("task", ""),
                "stop_reason": stop.get("stop_reason", "(no stop)"),
                "steps": stop.get("steps", "?"),
                "cost_usd": stop.get("cost_usd", 0.0),
                "path": str(path),
            }
        )
    return rows


def cmd_trace(args) -> int:
    out = Renderer()
    if not args.run:
        out.trace_table(list_traces())
        return 0
    path = find_trace(args.run)
    for event in read_trace(path):
        out(event)
    out.trace_path(path)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="agent", description="The Lab 5 agent")
    sub = parser.add_subparsers(dest="command")
    run = sub.add_parser("run", help="interactive session, or one question with -q")
    run.add_argument("-q", "--question")
    run.add_argument("--fault", action="append", help="<tool>:transient, repeatable")
    run.add_argument("--temp", help="a number, or `serving` (default)")
    run.add_argument("--trace-dir", default=INTERACTIVE_TRACES)
    demo = sub.add_parser("demo", help="the four agent.yml demo tasks")
    demo.add_argument("--temp", help="a number, or `serving` (default: temperature)")
    demo.add_argument("--trace-dir", default=DEMO_TRACES)
    trace = sub.add_parser("trace", help="replay a saved trace, or list them")
    trace.add_argument("run", nargs="?")
    args = parser.parse_args(argv)
    if args.command is None:
        args = parser.parse_args(["run", *(argv or [])])
    return {"run": cmd_run, "demo": cmd_demo, "trace": cmd_trace}[args.command](args)
