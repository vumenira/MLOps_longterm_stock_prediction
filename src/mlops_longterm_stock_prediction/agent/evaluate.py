import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from rich.markup import escape

from mlops_longterm_stock_prediction.agent.cli import (
    build_agent,
    ensure_services,
    snapshot_line,
)
from mlops_longterm_stock_prediction.agent.config import (
    agent_config_sha,
    load_agent_config,
    resolve_temperature,
)
from mlops_longterm_stock_prediction.agent.criteria import (
    TASKS,
    evaluate_trace,
    load_tasks,
)
from mlops_longterm_stock_prediction.agent.loop import run_task, start_for
from mlops_longterm_stock_prediction.agent.render import Renderer
from mlops_longterm_stock_prediction.agent.tools import parse_faults
from mlops_longterm_stock_prediction.agent.trace import read_trace
from mlops_longterm_stock_prediction.rag.config import load_rag_config
from mlops_longterm_stock_prediction.rag.llm import make_client
from mlops_longterm_stock_prediction.rag.prompts import file_sha, prompt_sha
from mlops_longterm_stock_prediction.rag.tracking import git_commit

EXPERIMENT = "agent_eval"
TRACE_ROOT = Path("eval/agent_traces")


def summarize(results: list[dict]) -> dict:
    steps = np.array([r["steps"] for r in results])
    tokens = np.array([r["tokens_in"] + r["tokens_out"] for r in results])
    costs = np.array([r["cost_usd"] for r in results])
    latency = np.array([r["latency_s"] for r in results])
    passed = sum(r["passed"] for r in results)
    return {
        "n_tasks": len(results),
        "n_passed": passed,
        "pass_rate": round(passed / len(results), 4),
        "mean_steps": round(float(steps.mean()), 3),
        "max_steps": int(steps.max()),
        "mean_tokens": round(float(tokens.mean()), 1),
        "mean_cost_usd": round(float(costs.mean()), 6),
        "total_cost_usd": round(float(costs.sum()), 6),
        "latency_p50_s": round(float(np.percentile(latency, 50)), 3),
        "latency_p95_s": round(float(np.percentile(latency, 95)), 3),
    }


def result_row(task: dict, trace_path: Path, events: list[dict]) -> dict:
    stop = events[-1]
    verdict = evaluate_trace(task, events)
    return {
        "id": task["id"],
        "task": task["task"],
        "fault": task.get("fault"),
        "run_id": events[0]["run_id"],
        "trace": trace_path.name,
        "stop_reason": stop.get("stop_reason"),
        "passed": verdict["passed"],
        "failed": verdict["failed"],
        "steps": stop.get("steps", 0),
        "tokens_in": stop.get("tokens_in", 0),
        "tokens_out": stop.get("tokens_out", 0),
        "cost_usd": stop.get("cost_usd", 0.0),
        "latency_s": stop.get("latency_s", 0.0),
    }


def log_mlflow(summary: dict, tags: dict, run_dir: Path) -> str:
    import mlflow
    from databricks.sdk import WorkspaceClient

    user = WorkspaceClient().current_user.me().user_name
    mlflow.set_tracking_uri("databricks")
    mlflow.set_experiment(f"/Users/{user}/{EXPERIMENT}")
    with mlflow.start_run(run_name=run_dir.name) as run:
        mlflow.set_tags(tags)
        mlflow.log_params(tags)
        mlflow.log_metrics(
            {k: v for k, v in summary.items() if isinstance(v, int | float)}
        )
        mlflow.log_artifact(str(run_dir / "results.jsonl"))
        mlflow.log_artifact(str(run_dir / "summary.json"))
    return run.info.run_id


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run the agent evaluation set")
    parser.add_argument("--temp", default="0", help="0, serving, or a number")
    parser.add_argument("--tasks", default=str(TASKS))
    parser.add_argument("--only", help="comma-separated task ids")
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args(argv)

    config = load_agent_config()
    temperature = resolve_temperature(config, args.temp)
    tasks = load_tasks(args.tasks)
    if args.only:
        keep = set(args.only.split(","))
        tasks = [t for t in tasks if t["id"] in keep]
    out = Renderer()
    if not ensure_services(config, out):
        return 1
    out.print(snapshot_line(config), "dim")

    label = "serving" if args.temp == "serving" else f"t{temperature:g}"
    run_dir = TRACE_ROOT / f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{label}"
    commit = git_commit()
    client = make_client(load_rag_config()["llm"]["base_url"])
    results = []
    for task in tasks:
        faults = parse_faults([task["fault"]] if task.get("fault") else [])
        agent = build_agent(config, temperature, faults, client)
        out.print(f"\n[bold]== {task['id']}[/bold]")
        start = start_for(agent, task["task"], temperature, commit, faults)
        _, path = run_task(agent, task["task"], run_dir, start, emit=out)
        row = result_row(task, path, read_trace(path))
        results.append(row)
        verdict = "PASS" if row["passed"] else f"FAIL {row['failed']}"
        out.print(escape(verdict), "green" if row["passed"] else "red")

    summary = {
        "eval_run_id": run_dir.name,
        "model": config["model"],
        "temperature": temperature,
        **summarize(results),
    }
    tags = {
        "eval_run_id": run_dir.name,
        "model": config["model"],
        "temperature": temperature,
        "tasks_sha": file_sha(args.tasks)[:12],
        "prompt_sha.agent_system": prompt_sha("agent_system")[:12],
        "agent_config_sha": agent_config_sha(config),
        "commit": commit,
        "n_tasks": len(tasks),
    }
    summary["tags"] = tags
    (run_dir / "results.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in results)
    )
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if not args.no_mlflow:
        summary["mlflow_run_id"] = log_mlflow(summary, tags, run_dir)
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    out.print(
        escape(json.dumps({k: v for k, v in summary.items() if k != "tags"}, indent=2))
    )
    out.print(f"results in {run_dir}", "dim")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    raise SystemExit(main())
