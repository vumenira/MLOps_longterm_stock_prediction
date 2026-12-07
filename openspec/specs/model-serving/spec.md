# model-serving Specification

## Purpose
Serves the registered forecast model online: a client sends the features of one ticker and date and gets the five quantiles, from the model version that currently carries the serving alias.

## Requirements

### Requirement: Prediction endpoint
The ML service SHALL accept a POST to `/predict` with a ticker, an as-of date and the model's feature values for one or more rows, and SHALL return for each row the five quantiles, the registered model name, the in-cluster version, the Unity Catalog version it mirrors and the alias it was loaded by.

#### Scenario: One row
- **WHEN** a client posts one row with all features
- **THEN** the response has q10 ≤ q25 ≤ q50 ≤ q75 ≤ q90 and names the model version that produced them

#### Scenario: Missing feature column
- **WHEN** a row lacks a feature the model needs
- **THEN** the service answers 422 naming the missing feature and counts the request as an error

### Requirement: Readiness means the model is loaded
The ML service SHALL report ready on `/health/ready` only after the model has been loaded from the registry and one prediction on a stored input example has succeeded, and SHALL report live on `/health/live` while the process serves HTTP.

#### Scenario: Model absent at start-up
- **WHEN** the service starts and the registry has no version with the configured alias
- **THEN** `/health/ready` returns 503, the pod is not ready, and the cluster sends it no traffic

#### Scenario: Model loaded
- **WHEN** the model is loaded and the example prediction succeeded
- **THEN** `/health/ready` returns 200 with the model version

### Requirement: Model chosen by registry alias
The ML service SHALL load its model as `models:/<name>@<alias>` from the tracking server named in its configuration, never from a path in the image; the alias SHALL come from configuration.

#### Scenario: Promotion without a rebuild
- **WHEN** the alias is moved from version 9 to version 10 in the registry and the Deployment is restarted with the same image
- **THEN** `/predict` reports version 10

### Requirement: Service metrics
The ML service SHALL expose on `/metrics`, in Prometheus format, the request count by endpoint and status, the request latency as a histogram, the prediction error count and the served model version.

#### Scenario: Scrape after requests
- **WHEN** ten predictions were served and Prometheus scrapes `/metrics`
- **THEN** the request counter for `/predict` with status 200 has grown by ten

### Requirement: Every served row is logged
The ML service SHALL append one record per served row to a persistent request log, with the time, request id, ticker, as-of date, all feature values, the five quantiles and the in-cluster and source model versions, and SHALL count written and failed log records in its metrics.

#### Scenario: Batch request logged
- **WHEN** a request with 20 rows is served
- **THEN** 20 records with the same request id are in the log and the written-records counter grew by 20

#### Scenario: Log not writable
- **WHEN** a record cannot be written
- **THEN** the prediction is still returned and the failed-records counter grows, so an alert can fire
