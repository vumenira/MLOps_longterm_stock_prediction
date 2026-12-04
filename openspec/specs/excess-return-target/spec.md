# excess-return-target Specification

## Purpose

Defines the quantity the forecasting models predict: a stock's excess total return over a market benchmark across the label horizon, and the rules that keep its two sides comparable and traceable.

## Requirements

### Requirement: Both sides of the excess return are total returns
The label SHALL be the stock's total return over the horizon minus the benchmark's total return over the same trading days. Both returns SHALL come from prices adjusted for dividends and splits by the same method.

#### Scenario: Benchmark pays dividends
- **WHEN** a stock and the benchmark have identical price paths and identical dividends over the horizon
- **THEN** the label is 0

#### Scenario: Known returns
- **WHEN** the stock's adjusted close rises by 10% and the benchmark's adjusted close by 5% over the horizon
- **THEN** the label is 0.05

### Requirement: The benchmark is the SPY ETF
The benchmark SHALL be SPY, taken from the same price source and ingestion batch as the stocks.

#### Scenario: Ingestion includes the benchmark
- **WHEN** a price batch is extracted
- **THEN** it contains SPY rows for the trading days of the batch, and the quality gate fails the batch if SPY is missing

### Requirement: Relative features use the same benchmark as the label
Features defined relative to the market (`rel_ret_3m`, `rel_ret_12m`) SHALL use the same benchmark series as the label.

#### Scenario: Relative return feature
- **WHEN** a stock's 12-month total return is 20% and SPY's is 12%
- **THEN** `rel_ret_12m` for that row is 0.08

### Requirement: Only universe tickers are forecast targets
Features and labels SHALL be produced only for tickers in the universe file. The benchmark and any other ticker present in the price table SHALL not get feature or label rows.

#### Scenario: Old benchmark rows remain in the price table
- **WHEN** the price table still contains `^GSPC` rows from earlier batches
- **THEN** the feature table and the labels contain no `^GSPC` rows, and the features are unchanged by their presence

### Requirement: The target definition is part of the lineage
Every training run and registered model version SHALL carry a `benchmark` tag with the benchmark ticker, and a change of the target definition SHALL produce a new `feature_version`.

#### Scenario: New model version after the change
- **WHEN** the train job registers a model after this change
- **THEN** the model version has the tag `benchmark=SPY` and was trained on `feature_version` `v2`

#### Scenario: Old version stays reproducible
- **WHEN** `make reproduce` runs for a version trained before this change
- **THEN** it reads the Delta versions and the `feature_version` that version was trained on and matches its logged test pinball loss
