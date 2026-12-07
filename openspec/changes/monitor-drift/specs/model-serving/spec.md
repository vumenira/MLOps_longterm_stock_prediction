# Spec Delta

## ADDED Requirements

### Requirement: Every served row is logged
The ML service SHALL append one record per served row to a persistent request log, with the time, request id, ticker, as-of date, all feature values, the five quantiles and the in-cluster and source model versions, and SHALL count written and failed log records in its metrics.

#### Scenario: Batch request logged
- **WHEN** a request with 20 rows is served
- **THEN** 20 records with the same request id are in the log and the written-records counter grew by 20

#### Scenario: Log not writable
- **WHEN** a record cannot be written
- **THEN** the prediction is still returned and the failed-records counter grows, so an alert can fire
