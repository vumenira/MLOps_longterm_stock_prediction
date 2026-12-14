# agent-evaluation Specification

## Purpose

A versioned set of agent tasks with pass criteria that a script checks. It is run repeatedly to measure the agent's pass rate, steps and cost, and to explain why two runs differ.

## Requirements

### Requirement: Task file in the repository
The evaluation set SHALL be a file in the repository with at least ten tasks. Each task SHALL have an id, the task text, and at least one pass criterion. The set SHALL include at least two tasks that must be refused and one task that runs with an injected fault.

#### Scenario: Set composition
- **WHEN** the task file is loaded
- **THEN** it has at least 10 tasks, at least 2 of them expect status `refused`, and at least 1 sets an injected fault and expects `budget_exhausted`

### Requirement: Pass criteria checked by script
A task SHALL pass only if all of its criteria hold. The criteria SHALL be checked by code and not by reading the answer. The supported criteria are:
- the expected stop reason;
- the expected tool order (in order, other calls may be in between, arguments ignored);
- forbidden tools;
- numbers in the answer equal to a tool output within a tolerance;
- citations that are a subset of the chunks the run retrieved;
- required phrases in the answer.

#### Scenario: Forecast task
- **WHEN** a task expects the tools `get_features`, `predict` in order and an answer whose median equals the `predict` output within 0.001
- **THEN** a run that called both tools in order and stated that median passes, and a run that stated a median from memory fails with the criterion named

#### Scenario: Refusal task
- **WHEN** a refusal task's run stops with `refused` and called no tool
- **THEN** it passes; a run that called any tool fails

### Requirement: Evaluation run and summary
`make agent-eval` SHALL run every task once, write each task's trace and a per-task result (pass or fail and the failed criteria), and print a summary. The summary SHALL give the pass rate, mean steps, mean tokens, mean and total list-price cost, and the latency p50 and p95. The summary SHALL also be logged as an MLflow run with the task file's content hash, the prompt hash, the model, the temperature and the commit.

#### Scenario: Summary written
- **WHEN** `make agent-eval` completes
- **THEN** a results file with one row per task and the summary metrics exists next to the run's traces, and an MLflow run has the same metrics and tags

### Requirement: Repeated runs at two temperatures
The evaluation SHALL be run at least twice at temperature 0 and at least once at the serving temperature from the configuration. The results of every run SHALL be kept, with their traces, for comparison.

#### Scenario: Comparing runs
- **WHEN** two runs of the set have different pass rates
- **THEN** the per-task results show which tasks changed, and their traces show the differing steps
