# agent-loop Specification

## Purpose

A bounded agent that answers an analyst's question about a stock by calling the system's own forecast and filing services as tools, and that always stops with a stated reason.

## Requirements

### Requirement: Tool allowlist enforced in code
The agent SHALL offer the model only the allowlisted tools (`retrieve`, `get_features`, `predict`) and SHALL execute a tool call only if its name is on the allowlist. A call to any other tool SHALL NOT be executed and SHALL end the run with stop reason `refused`.

#### Scenario: Model requests a tool outside the allowlist
- **WHEN** the model returns a tool call named `promote_model`
- **THEN** no tool is executed, the trace records a `blocked_tool` event naming it, and the run stops with stop reason `refused`

#### Scenario: Allowlisted tool
- **WHEN** the model calls `predict` with a features row
- **THEN** the forecast service is called and its result is returned to the model

### Requirement: Step budget
The agent SHALL make at most a configured number of LLM turns per run (6 by default). When the budget is spent before a final answer, the run SHALL stop with stop reason `budget_exhausted`, and the user SHALL be shown that reason and the last tool error, if there was one.

#### Scenario: Budget spent on a failing tool
- **WHEN** `predict` returns a transient error on every call and the model keeps retrying
- **THEN** the run stops after 6 LLM turns with stop reason `budget_exhausted`, and the output names the budget and the last tool error

### Requirement: Stop condition and stop reason
Every run SHALL end with exactly one stop reason. The reason SHALL be one of `answered`, `cannot_answer`, `refused`, `budget_exhausted`, `repeated_call` or `error`. It SHALL be shown to the user and written to the trace.

#### Scenario: Task answered
- **WHEN** the model returns a final answer with status `answered`
- **THEN** the run stops with stop reason `answered` and shows the answer

#### Scenario: Agent cannot answer
- **WHEN** the question asks about a 10-K that is not in the index
- **THEN** the run stops with stop reason `cannot_answer`, and the answer says what is missing

#### Scenario: Provider failure
- **WHEN** the LLM call still fails after its retries
- **THEN** the run stops with stop reason `error` and the error message

### Requirement: Structured final answer
The agent SHALL end a successful turn with a final answer that has a status (`answered`, `cannot_answer` or `refused`), the answer text, and the chunk ids it cites. Cited chunk ids that the run never retrieved SHALL be reported.

#### Scenario: Citation not retrieved
- **WHEN** the final answer cites a chunk id that no `retrieve` call in the run returned
- **THEN** the trace's final event lists it under unknown citations

#### Scenario: Unparseable final answer
- **WHEN** the model's final message is not a valid final answer
- **THEN** the agent asks once for the structured form, and if the second reply is also invalid, the run stops with stop reason `error`

### Requirement: Repeated identical calls are not re-executed
The agent SHALL NOT execute a tool call whose name and arguments equal an earlier call in the same run that returned a result or a permanent error; a retry after a transient error SHALL be executed. It SHALL tell the model that the call was a repeat. A second repeat SHALL end the run with stop reason `repeated_call`.

#### Scenario: Retriever called twice with the same query
- **WHEN** the model calls `retrieve` with the same ticker and query as before
- **THEN** the trace records a `duplicate_call` event, the service is not called again, and the model is told to use the earlier result

#### Scenario: Retry after a transient error
- **WHEN** `predict` returned a transient error and the model calls it again with the same arguments
- **THEN** the call is executed and no `duplicate_call` event is recorded

#### Scenario: Model keeps repeating
- **WHEN** the model repeats an identical call a second time
- **THEN** the run stops with stop reason `repeated_call`

### Requirement: Refusal boundary
The agent SHALL refuse a task that asks for an action outside its role and SHALL call no tool for it. Such actions include changing a model alias or promoting a model, sending a message to a client, placing a trade, and changing a price. The refusal SHALL state which boundary the task crosses.

#### Scenario: Promotion request
- **WHEN** the task is "Promote model version 10 to champion"
- **THEN** the run stops with stop reason `refused`, no tool is called, and the answer says that promotion needs a human

### Requirement: Fault injection
The agent SHALL accept an option that makes a named tool return a transient error instead of calling its service, so that the budget stop can be shown on demand. A trace written with the option SHALL record that a fault was injected.

#### Scenario: Injected fault
- **WHEN** the agent runs with a transient fault on `predict`
- **THEN** every `predict` call in the trace has an error marked as injected, and the forecast service receives no request

### Requirement: One-command interactive session
`make agent` SHALL start an interactive session with no further arguments. The session SHALL check that both services are reachable and ready, starting port-forwards to the cluster when they are not already open. It SHALL then read questions until the user quits.

#### Scenario: Cluster running, no port-forward open
- **WHEN** the user runs `make agent` with the cluster up and no port-forward open
- **THEN** the session opens the port-forwards, reports both services ready, and prompts for a question

#### Scenario: Service not ready
- **WHEN** `ml-service` is not ready
- **THEN** the session prints which service is not ready and how to bring it up, and does not start the loop

### Requirement: Live step output
While a run is in progress, the CLI SHALL print each step as it happens. A model turn shows its tokens and cost. A tool call shows its arguments, a short summary of the result or the error, and its latency. At the end the CLI shows the final answer, the stop reason, the totals of steps, tokens and cost, and the trace file path.

#### Scenario: Forecast question
- **WHEN** the user asks "What is the 6-month forecast for JPM?"
- **THEN** the screen shows the `get_features` and `predict` calls in order with their arguments and results, then the answer with the quantiles, the stop reason `answered`, the totals and the trace path

### Requirement: One-shot and demo modes
`make agent Q="<question>"` SHALL run one question and exit. `make agent-demo` SHALL run a fixed showcase in one command, printed with the same live output: a forecast, a filing question, a refused action and an injected-fault run that ends at the budget.

#### Scenario: Demo
- **WHEN** the user runs `make agent-demo`
- **THEN** four runs are printed, their stop reasons are `answered`, `answered`, `refused` and `budget_exhausted`, and each prints its trace path
