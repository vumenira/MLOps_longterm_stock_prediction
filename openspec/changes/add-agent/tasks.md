# Tasks

## 1. Spike and configuration

- [x] 1.1 Run a throwaway spike (in the scratchpad, not committed) against `databricks-meta-llama-3-3-70b-instruct` with `tools=` (the `retrieve`, `get_features`, `predict` and `final_answer` schemas) on five prompts:
  - a forecast;
  - a filing question;
  - a combined question;
  - a refusal;
  - a request for a tool that does not exist.

  Verify that the replies carry well-formed `tool_calls` with JSON arguments. Decide between native tool calling and the prompt-based JSON fallback (design Decision 2), and note the result for design.md 7.1.
- [x] 1.2 Add `configs/agent.yml` (design Decision 10a), `prompts/agent_system.md` (boundary list, retry rule, number format with three decimals, `final_answer` contract) and the `agent/` package skeleton. Declare `rich` in `pyproject.toml` and run `uv lock`. Verify that `uv lock --check` passes and that no new package is downloaded (it is already in the lock). Verify that `prompt_sha("agent_system")` works with the existing `rag/prompts.py` helper.

## 2. Tools and the retrieve endpoint

- [x] 2.1 Add `POST /retrieve` to `serving/llm_app.py` (spec `filing-qa-service`): reuse the `Retriever`, return chunk id, section, score and text, and the `index_sha`. Unknown ticker → 422 listing the tickers; not ready → 503. Add tests to `tests/test_serving_llm_app.py`:
  - chunks are returned in score order;
  - 422 on an unknown ticker;
  - 503 when not ready;
  - no token counter moves;
  - the request counter has the path `/retrieve`.

  Verify that `make test` passes.
- [x] 2.2 Write `scripts/export_features.py` and `make export-features` (design Decision 8, reusing `query()` from `export_monitoring.py`). It writes `.cache/agent/features.parquet` and `features.json`. Add a test of the local part (latest row per ticker, NaN → None, metadata) on a synthetic frame. Run the real export, and verify that it prints 100 tickers, the latest as-of date and a `gold.features@v<N>` version.
- [x] 2.3 Write `agent/tools.py` (spec `agent-tools`, design Decision 7). It has the three tools with JSON schemas, the uniform result or error with `transient` or `permanent`, the timeouts, `features_match_snapshot`, and fault injection. Add tests with a fake HTTP session (monkeypatched `requests`, no new dependency):
  - a 5xx and a timeout give transient;
  - a 422 gives permanent with the service message;
  - an unknown ticker gives permanent;
  - a missing snapshot gives the `make export-features` hint;
  - an injected fault makes no HTTP call;
  - a mismatch flag is set when one feature differs.

  Verify that `make test` passes.

## 3. Trace

- [x] 3.1 Write `agent/trace.py` (spec `agent-tracing`, design Decision 9). It has the `TraceWriter` (flush per line), the event builders for `start`, `llm`, `tool`, `blocked_tool`, `duplicate_call` and `stop`, the cost from the `rag.yml` prices, and `retrieve` previews cut to 200 characters. Add tests:
  - a written trace parses line by line, ending in `stop`;
  - 2,000 tokens in and 100 out on Llama 3.3 cost 0.00115 USD;
  - a `retrieve` event holds previews, not full texts;
  - a writer closed mid-run keeps the earlier lines.

  Verify that `make test` passes.

## 4. Agent loop

- [x] 4.1 Write `agent/loop.py` (spec `agent-loop`, design Decisions 1, 3–6). It covers:
  - the allowlist check;
  - the budget in LLM turns;
  - at most 3 tools per turn;
  - the `final_answer` validation and the single nudge;
  - the duplicate guard (successes and permanent errors only);
  - the stop reasons;
  - unknown citations;
  - the provider error → `error`.

  The tool-calling adapter is behind a small interface, so that the fallback from 1.1 is a swap. Add tests with a scripted fake LLM and fake tools:
  - forecast path → `answered`, events in the order of the spec;
  - `promote_model` requested → `blocked_tool`, `refused`, nothing executed;
  - a transient fault on every `predict` → `budget_exhausted` after 6 turns, with retries executed (not deduplicated);
  - the same `retrieve` twice → `duplicate_call`, and three times → `repeated_call`;
  - plain text twice → `error`;
  - a cited id never retrieved → listed as unknown.

  Verify that `make test` passes.

## 5. CLI and demo

- [x] 5.1 Add `forward` to `scripts/cluster.sh` (reuse `port_forward()`, no smoke). Write `agent/cli.py` and `agent/__main__.py`:
  - the readiness check, auto-forwarding when needed, and the not-ready message;
  - the REPL, `Q=` one-shot, `FAULT=` and `TEMP=`;
  - the live `rich` renderer (design Decision 10);
  - interactive traces to `.cache/agent/traces/`.

  Add the Makefile targets `agent` and `agent-trace`. Add a test that the renderer prints every event kind of a fixture trace without error. With the cluster up and no forwards open, verify that `make agent` opens them, reports both services ready and answers "What is the 6-month forecast for JPM?" with the steps shown live.
- [x] 5.2 Add `make agent-trace RUN=<id|path>`, which replays through the same renderer, and its no-argument listing (latest traces with task, stop reason, steps, cost). Verify that it on the trace from 5.1 prints the same steps as the live run.
- [x] 5.3 Add `make agent-demo`, which runs the four `agent.yml: demo` tasks (forecast, filing question, promotion request, forecast with `predict:transient`) and writes their traces to `eval/agent_traces/demo/`. Run it on the redeployed cluster (needs 6.1), and verify the stop reasons `answered`, `answered`, `refused`, `budget_exhausted`. Commit the four traces.

## 6. Deploy

- [x] 6.1 Commit, then run `make images` and `make up`. Verify that `make smoke` still passes, that `curl -X POST localhost:18001/retrieve` returns JNJ chunks, and that `/metrics` on `llm-service` shows `path="/retrieve"`.

## 7. Evaluation

- [x] 7.1 Write `eval/agent_tasks.jsonl` with the 12 tasks of design Decision 11, and `agent/criteria.py` with the criteria of spec `agent-evaluation`:
  - `stop_reason`;
  - `tools_in_order` (in order, other calls allowed, arguments ignored);
  - `forbidden_tools`;
  - `numbers_match` (expected values read from the trace's `predict` results, ±0.001);
  - `citations_subset`;
  - `answer_contains`.

  Add tests per criterion on hand-made traces (a pass and a fail each, including a median stated from memory that fails `numbers_match`), and a test that the file has ≥ 10 tasks, ≥ 2 refusals and 1 fault task. Verify that `make test` passes.
- [x] 7.2 Write `agent/evaluate.py` and `make agent-eval TEMP=0|serving`. Each run writes:
  - its traces, `results.jsonl` and `summary.json` to `eval/agent_traces/<eval_run_id>/`;
  - the summary: pass rate, mean and max steps, mean tokens, mean and total USD, p50 and p95 latency;
  - an MLflow run in the Databricks experiment `agent_eval`, with the task-set content hash, the prompt hash, the config hash, the model, the temperature and the commit.

  Add a test of the summary on fixture results. Verify on one real run that the summary file and the MLflow run hold the same numbers.
- [x] 7.3 Run the set twice at temperature 0 and once at `serving_temperature`, and commit the three run folders. Verify that each has 12 traces. Record per run the pass rate, mean steps and mean cost, and list the tasks that differ between runs, with the trace step where they diverge.

## 8. Documentation and submission

- [x] 8.1 Update docs/design.md:
  - 5.5: may do without a human (answer a filing question, fetch a forecast, draft an answer) and may not (promote or move an alias, message a client, trade, change a price), and where each is enforced (the allowlist line, the system prompt, the refusal tasks);
  - 6.1: the agent-loop mermaid diagram with our component names (Appendix 3 template: budget = 6, stop condition, allowlist, `retrieve` → llm-service, `predict` → ml-service, `get_features` → snapshot, traces → JSONL);
  - 6.7: cost per task and per evaluation run;
  - 6.8: the agent as a consumer of `/retrieve` and `/predict`;
  - 6.9: the risks from design.md;
  - 7.1: plain Python versus ADK, LangGraph and the OpenAI Agents SDK, and native tool calling versus the fallback (result of 1.1);
  - 7.2: the three-run table and the one-paragraph explanation of the difference;
  - 7.4 Lab 5 done;
  - 7.5 changelog.

  Verify that every number equals `summary.json` of the committed runs.
- [x] 8.2 Update README:
  - a "Agent (Lab 5)" section with `make export-features`, `make agent`, `make agent Q=...`, `make agent-demo`, `make agent-trace`, `make agent-eval`;
  - one printed excerpt of the budget trace and one of the refusal trace;
  - the results table;
  - the scorecard row "Agent traced and evaluated | persisted traces in `eval/agent_traces/` and a 12-task evaluation run three times | Lab 5".

  Verify that the commands run as written from a clean shell with the cluster up.
- [ ] 8.3 Final check: verify that `make lint`, `make format-check` and `make test` pass, that CI is green on the PR, and that `git grep` finds no token in the committed traces.

## Workflow follow-up

- Open the PR, get it reviewed, merge on the owner's word.
- Archive the change with `/opsx:archive` (specs `agent-loop`, `agent-tools`, `agent-tracing`, `agent-evaluation` become main specs; `filing-qa-service` gains `/retrieve`).
- Tag the merge commit `lab-5` and push the tag.
- Write the defense-preparation handoff (separate session).
