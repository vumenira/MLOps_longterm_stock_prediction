# Proposal

## Why

Lab 5 asks for an agent that calls the system's own services as tools: the Lab 3 retriever and the Lab 4 forecast endpoint. It grades the agent's operational properties, not its cleverness: a tool allowlist, a step budget, a stop condition with a stated reason, a persisted trace of every call with its cost, and an evaluation run at least twice. The serving stack from Lab 4 is running, but neither service exposes what an agent needs. The filing service answers whole questions (`/ask`) and does not return raw chunks. The forecast service needs the 13 features of a ticker, and an agent has no way to get them. The agent also has to be easy to show live at the final demonstration, with one short command and every step visible as it happens.

## What Changes

- **Retriever as a tool:** a new `POST /retrieve` endpoint on `llm-service`. It returns the top-k chunks for a ticker and a query (chunk id, section, score, text) and makes no LLM call. `/ask` is unchanged.
- **Features for the forecast tool:** a one-off export of the latest `gold.features` row per ticker (the 100-stock universe) to `.cache/agent/features.parquet` (`make export-features`). The agent's `get_features(ticker)` tool reads that file. The file is never committed, because of the Yahoo terms.
- **The agent:** a plain-Python loop, with no framework, over the OpenAI-compatible tool calling of the Databricks Foundation Model API (Llama 3.3 70B), the same provider and configuration file as Lab 3.
  - The allowlist is `retrieve`, `get_features` and `predict`. The executor checks it, so a tool outside the list is never run.
  - The step budget is 6 LLM turns.
  - The agent ends with a structured final answer: `status` (one of answered, cannot_answer, refused), the answer and the cited chunks.
  - A run stops for exactly one reason, recorded in the trace: `answered`, `cannot_answer`, `refused`, `budget_exhausted`, `repeated_call` or `error`.
  - An identical repeated tool call is not executed again.
  - A fault-injection flag makes a chosen tool return a transient error, which shows the budget stop.
  - Tool calls have timeouts.
- **Traces:** every run writes one JSON-lines file. It records the task, each LLM turn (tokens in and out, latency, list-price USD) and each tool call (name, arguments, output summary, latency, error), then the stop reason and the totals. The traces of the evaluation runs, and the traces shown at the defense, are committed under `eval/agent_traces/`.
- **Demo-friendly CLI:**
  - `make agent` opens an interactive session. It starts the port-forwards to both services itself, checks that both are ready, and prints every step live as it happens: tool, arguments, a short result, tokens, cost, then the stop reason and the trace path.
  - `make agent Q="..."` runs one question.
  - `make agent-trace RUN=<id|path>` pretty-prints a saved trace.
  - `make agent-demo` runs a short scripted showcase: a forecast, a filing question, a refusal and the budget stop with an injected fault.
- **Evaluation:** `eval/agent_tasks.jsonl` holds 12 tasks, each with pass criteria a script checks: the expected tool order, the expected status, numbers that must match the tool output, and citations that must be a subset of the retrieved chunks. Three tasks must be refused and one ends at the budget. `make agent-eval` runs the set. It writes the traces and one summary row per run, with pass rate, mean steps, mean tokens and mean cost, and logs that row as an MLflow run. The set is run twice at temperature 0 and once at the serving temperature.
- **Docs:** design.md:
  - 5.5: what the agent may and may not do without a human;
  - 6.1: the agent loop diagram;
  - 6.7, 6.8, 6.9;
  - 7.1: plain Python versus ADK and LangGraph;
  - 7.2: the evaluation results;
  - 7.4, 7.5.

  README: a Lab 5 section with the commands and the scorecard row "Agent traced and evaluated". Tag `lab-5`.

## Capabilities

### New Capabilities
- `agent-loop`: the bounded agent. It covers the tool allowlist enforced in code, the step budget, the stop condition and stop reasons, the duplicate-call guard, the structured final answer, the refusal boundary, fault injection, and the interactive and one-shot CLI.
- `agent-tools`: the tool contracts the agent calls. These are `retrieve` (over `llm-service /retrieve`), `get_features` (over the exported feature snapshot) and `predict` (over `ml-service /predict`), with their timeouts and error shape.
- `agent-tracing`: the per-run JSON-lines trace, with its events, tokens, latency and list-price cost, and the trace viewer.
- `agent-evaluation`: the task file, the pass criteria checked by script, the repeated runs and the summary metrics.

### Modified Capabilities
- `filing-qa-service`: adds the `POST /retrieve` endpoint (chunks without an LLM call) and its metric.

## Impact

- Code:
  - new package `src/mlops_longterm_stock_prediction/agent/` (loop, tools, trace, eval, CLI);
  - `serving/llm_app.py` (`/retrieve`);
  - a new script `scripts/export_features.py`;
  - a new prompt `prompts/agent_system.md`;
  - a new `agent:` section in `configs/rag.yml`, or its own config;
  - `Makefile` targets `agent`, `agent-demo`, `agent-trace`, `agent-eval`, `export-features`;
  - `scripts/cluster.sh` reuses its port-forward for the agent.
- Cluster: the `llm-service` image is rebuilt and redeployed (`make images`, `make up`). There are no new pods.
- Dependencies: nothing new to download. `rich` is already in `uv.lock` as a transitive dependency; it is declared explicitly for the live output, next to `openai` and `requests`.
- Cost: LLM calls go to the Databricks Foundation Model API, which is free on Free Edition. The trace states a list-price shadow cost from the prices in `rag.yml`.
- Tests: unit tests for the loop with a fake LLM and fake tools (budget, allowlist, duplicate guard, fault, stop reasons), the trace writer, the pass criteria and `/retrieve`.
