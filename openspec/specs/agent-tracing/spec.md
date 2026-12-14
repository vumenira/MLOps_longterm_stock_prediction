# agent-tracing Specification

## Purpose

A persisted record of every agent run that lets a reviewer, after the fact, see each model turn and tool call in order, with its input, output, time, tokens and cost, and why the run stopped.

## Requirements

### Requirement: One trace file per run
Every agent run SHALL write one JSON-lines file named by its run id, in a trace directory. The file SHALL be written event by event as the run progresses, so that a run that crashes still leaves the events before the crash.

#### Scenario: Run completes
- **WHEN** a run ends for any stop reason
- **THEN** its trace file exists and its last line is the `stop` event

#### Scenario: Run interrupted
- **WHEN** the user interrupts a run after two tool calls
- **THEN** the trace file holds the events up to and including those two calls

### Requirement: Trace events
A trace SHALL have the following events, in order:
- a `start` event: run id, task, model, temperature, budget, allowlist, commit, prompt hash, injected faults;
- an `llm` event per model turn: step, tokens in and out, latency, list-price USD, and the tool calls or final message it returned;
- a `tool` event per tool call: step, name, arguments, result summary or error, latency;
- a `stop` event: stop reason, final answer, cited and unknown chunk ids, total steps, tokens, latency and cost.

#### Scenario: Forecast run
- **WHEN** a run calls `get_features` and then `predict` before answering
- **THEN** the trace has `start`, `llm`, `tool(get_features)`, `llm`, `tool(predict)`, `llm` and `stop`, in that order

#### Scenario: Blocked and duplicate calls
- **WHEN** a tool call is blocked by the allowlist or skipped as a duplicate
- **THEN** the trace has a `blocked_tool` or `duplicate_call` event at that step, with the requested name and arguments

### Requirement: Cost is never empty
Every `llm` event and every `stop` event SHALL carry a cost in USD. It SHALL be computed from the provider-reported tokens and the per-model list prices in the configuration. The actual cost on Free Edition is 0, so the stated value is a list-price shadow cost, and the trace SHALL say so.

#### Scenario: Cost of a turn
- **WHEN** a turn of Llama 3.3 70B uses 2,000 tokens in and 100 out
- **THEN** its event carries 0.00115 USD (0.50 and 1.50 USD per million tokens in and out) and the price source

### Requirement: Tool output in the trace is bounded
A `tool` event SHALL hold the full structured result of `predict` and `get_features`. For `retrieve`, it SHALL hold the chunk ids, sections, scores and the first 200 characters of each text, so that trace files stay small enough to commit.

#### Scenario: Retrieve event
- **WHEN** `retrieve` returns 5 chunks
- **THEN** the event lists the 5 chunk ids with their scores and text previews, and not the full texts

### Requirement: Trace viewer
`make agent-trace RUN=<run id or path>` SHALL print a saved trace in the same step-by-step form as the live output, ending with the stop reason and the totals. Without `RUN`, it SHALL list the latest traces with their task, stop reason, steps and cost.

#### Scenario: Open a past run
- **WHEN** the reviewer runs `make agent-trace RUN=<id>` for a committed evaluation trace
- **THEN** every call of that run is printed in order, with its arguments, result, latency, tokens and cost
