# drift-monitoring Specification

## Purpose

Compares, on a schedule, what the served model sees and predicts with what it was trained on, and measures its quality once labels arrive, so that a change in the inputs or the outputs becomes a number on a dashboard.

## Requirements

### Requirement: Reference window from the champion's training data
The reference window SHALL be a fixed sample of the training-period rows of the Delta table version named in the served model version's data version tag, stored with that tag, the model version and the sampling seed.

#### Scenario: Reference traced to its data
- **WHEN** a reader opens the reference metadata
- **THEN** it names the Delta table version, the training period, the model version, the seed and the row count

### Requirement: Current window from the request log
The current window SHALL be the request-log records written in the last window length before the job's start, the length being configuration; the job SHALL NOT read any other source of served rows.

#### Scenario: Ten-minute window
- **WHEN** the job starts at 12:10 with a ten-minute window
- **THEN** it uses exactly the records logged after 12:00 and up to 12:10

### Requirement: Scheduled drift and quality job
A scheduled job SHALL compute, for each window with at least the configured minimum number of rows: a drift score per feature and the share of drifted features with Evidently, drift of the predicted median and of the 10–90 width against the reference predictions of the same model, and, for rows whose labels have arrived, coverage per quantile and the mean pinball loss.

#### Scenario: Window large enough
- **WHEN** the window has 300 rows
- **THEN** the job reports a drift score for each of the 13 features, the drifted share, both prediction drift scores and the row count

#### Scenario: Window too small
- **WHEN** the window has fewer rows than the minimum
- **THEN** the job reports only the row count and the window end time, and no drift score

#### Scenario: Labels arrived
- **WHEN** rows of the window have realized labels in the label store
- **THEN** the job reports coverage of each quantile and the pinball loss over those rows, and their count

### Requirement: Metrics published to the metrics store
The job SHALL push every number it computes, the window end time and its own completion time to the Pushgateway, and SHALL keep each report as a run in the in-cluster tracking server.

#### Scenario: Report kept
- **WHEN** a job run completes
- **THEN** the Pushgateway holds its metrics and the tracking server has a run with the report and the window bounds

### Requirement: Dashboard over windows
A dashboard SHALL show over time at least the drift score of `ret_12m`, the drifted share, prediction drift, the window row count, and the request rate, p95 latency and error rate of both services.

#### Scenario: Two windows visible
- **WHEN** two job runs have completed with traffic in both windows
- **THEN** the dashboard shows two points of the `ret_12m` drift score and the request rate for both periods
