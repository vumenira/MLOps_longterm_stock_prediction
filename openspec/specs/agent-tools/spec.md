# agent-tools Specification

## Purpose

The contracts of the tools the agent may call. Each tool is a thin client over one of the project's own services or data snapshots, and returns results and errors in one shape the agent loop can reason about.

## Requirements

### Requirement: Uniform tool result
Every tool SHALL return either a result or an error. An error SHALL state whether it is transient (retrying may help: a timeout, a connection failure, a 5xx response) or permanent (it will not: a 4xx response or an unknown ticker). A tool SHALL NOT raise past the agent loop.

#### Scenario: Service unreachable
- **WHEN** the forecast service cannot be reached
- **THEN** `predict` returns a transient error naming the service, and the loop continues

#### Scenario: Bad input
- **WHEN** `get_features` is called with a ticker outside the universe
- **THEN** it returns a permanent error that names the ticker and lists how many tickers exist

### Requirement: Tool timeouts
Every tool call SHALL have a timeout. It SHALL be 10 seconds for `predict` and `get_features` and 30 seconds for `retrieve`. A call that exceeds the timeout SHALL return a transient error.

#### Scenario: Slow retriever
- **WHEN** `/retrieve` does not answer within 30 seconds
- **THEN** `retrieve` returns a transient timeout error

### Requirement: retrieve tool
`retrieve(ticker, query, k?)` SHALL call the filing service's `/retrieve` endpoint. For each chunk it SHALL return the chunk id, the 10-K section, the similarity score and the text. The default k SHALL be the service's configured top-k.

#### Scenario: Ticker with a 10-K in the index
- **WHEN** `retrieve` is called for JNJ with the query "product liability lawsuits"
- **THEN** it returns up to k chunks of JNJ's 10-K, each with its chunk id, section, score and text

#### Scenario: Ticker without a 10-K in the index
- **WHEN** `retrieve` is called for a ticker that is not in the filing index
- **THEN** it returns a permanent error saying which tickers the index covers

### Requirement: get_features tool
`get_features(ticker)` SHALL return the latest exported feature row of the ticker: its as-of date and the 13 model features. It SHALL also return the snapshot's export date and source table version, so that the age of the data is visible.

#### Scenario: Known ticker
- **WHEN** `get_features` is called for JPM
- **THEN** it returns JPM's as-of date, the 13 features, and the snapshot's `exported_at` and `data_version`

#### Scenario: Snapshot missing
- **WHEN** the snapshot file does not exist
- **THEN** it returns a permanent error that says to run `make export-features`

### Requirement: predict tool
`predict(ticker, as_of, features)` SHALL call the forecast service's `/predict` endpoint with one row. It SHALL return the five quantiles of the 6-month excess return and the model name, version and alias that served them.

#### Scenario: Valid features
- **WHEN** `predict` is called with the row that `get_features` returned for JPM
- **THEN** it returns q0.1, q0.25, q0.5, q0.75 and q0.9 and the serving model's name, version and alias

#### Scenario: Missing feature
- **WHEN** the features lack `ret_12m`
- **THEN** it returns a permanent error carrying the service's 422 message, which names the feature

### Requirement: Feature snapshot export
`make export-features` SHALL write the latest `gold.features` row per ticker of the universe to a local, git-ignored file. It SHALL record the export time and the Delta version of the table it read, and it SHALL print the number of tickers and the latest as-of date.

#### Scenario: Export
- **WHEN** the user runs `make export-features`
- **THEN** a snapshot with one row per universe ticker is written, together with its table version, and the command prints the ticker count and the as-of date
