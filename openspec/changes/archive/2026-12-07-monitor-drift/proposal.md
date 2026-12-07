# Proposal

## Why

Lab 4 asks the deployed system to watch itself:
- a scheduled job compares what the ML service sees with what the model was trained on (input drift, prediction drift, and quality once labels arrive);
- a dashboard shows it next to the service metrics;
- an injected shift crosses a justified threshold, and the alert reaches a person.

design.md 6.6 has a first draft of the monitoring with unjustified thresholds and an email channel, and 7.3 is empty. The champion (v9) depends on a single feature, `ret_12m`. That gives the threshold a concrete consumer: a shift in `ret_12m` moves stocks between momentum buckets and changes every forecast the analyst reads.

## What Changes

- **Request log.** The ML service appends every served row (time, request id, ticker, as-of date, features, the five quantiles, the in-cluster and Unity Catalog model versions) to a JSON Lines file on a persistent volume. That log is the current window.
- **Monitoring data, exported once from Databricks** by `make export-monitoring` (laptop, statement execution API, one short SQL warehouse session). It goes to `.cache/monitoring/` and is not committed, because of the Yahoo terms:
  - **reference window:** a fixed sample of the champion's training rows, from the Delta version in its `data_version` tag;
  - **replay set:** held-out test-period rows with their realized labels.

  `make up` copies both into a monitoring volume in the cluster.
- **Drift job:** a Kubernetes CronJob every 10 minutes with Evidently `DataDriftPreset`:
  - per-feature drift scores and the share of drifted features;
  - prediction drift on the median and the 10–90 width (the reference predictions are made by the same model, loaded by alias);
  - coverage and pinball loss on rows whose labels have arrived;
  - the window's row count and end time.

  It pushes the numbers to the Prometheus Pushgateway and logs the HTML report as a run in the in-cluster MLflow.
- **Monitoring stack in the cluster:**
  - Prometheus scrapes `/metrics` of both services and the Pushgateway, and evaluates the alert rules;
  - Alertmanager routes alerts to a **Telegram bot** (built-in `telegram_configs`, with the token in a Secret);
  - Grafana shows a provisioned dashboard.
- **Alert rules:**
  - `ret_12m` drift beyond the threshold;
  - the request log is empty although requests were served ("a green job is not a fresh table");
  - the drift job is stale;
  - the error rate and p95 latency from design.md 6.6;
  - quantile coverage off by more than 5 points on matured labels.
- **Threshold justified from measurement.** The p-value of `ret_12m` is computed on clean held-out windows and on shifted windows before the threshold is chosen. A paragraph names the consumer, the accepted false-alarm rate and the cost of a missed drift.
- **Drift injection.** `scripts/replay.py` sends unchanged held-out rows first, then a batch with `ret_12m` × 1.5 in 30% of the rows, to `/predict`. The shift and the fraction are documented, and the current window is never edited by hand.
- **Proofs:**
  - a Grafana screenshot with two windows of a drift metric and a service metric;
  - the Telegram alert as received;
  - `kubectl get pods,svc` with every component ready.
- **Docs:**
  - design.md 5.5: who receives the alert and the first ten minutes;
  - 6.1: the drift-to-action diagram;
  - 6.6: metrics, thresholds, schedule, channel;
  - 6.7: monitoring cost;
  - 6.9;
  - 7.3: monitoring results;
  - 7.5.

  The README gets a monitoring section and the scorecard rows "Monitoring scheduled" and "Drift signal reaches a human". The tag `lab-4` follows the merge.

## Capabilities

### New Capabilities
- `drift-monitoring`: the reference and current windows, the scheduled drift and quality job, the metrics it publishes and the dashboard.
- `drift-alerting`: the alert rules and thresholds, their justification, the delivery to a person and the freshness alerts.

### Modified Capabilities
- `model-serving` (introduced by `serve-on-minikube`): the ML service logs every served row as the current window.

## Impact

- **Code:**
  - `src/mlops_longterm_stock_prediction/monitoring/` (`windows.py`, `drift.py`, `push.py`);
  - the request log in `serving/ml_app.py`;
  - `scripts/export_monitoring.py`, `scripts/replay.py`, `scripts/calibrate_threshold.py`.
- **Deploy:**
  - `deploy/monitor.Dockerfile` (the drift job image, tagged with the commit);
  - `deploy/k8s/monitoring/`: the CronJob, Prometheus with its rules, Pushgateway, Alertmanager, Grafana with the dashboard JSON, and two PVCs.

  No new top-level folder.
- **Dependencies:** a new group `monitoring` (`evidently`), installed only in the drift image and for the local calibration.
- **Secrets:** `telegram` (bot token and chat id) from the environment or `.env`.
- **Free Edition use:**
  - one SQL warehouse session for the export (a few minutes);
  - no LLM calls by the monitoring;
  - the drift job and the stack run on the laptop.
- **Memory:** about 0.8 GB more in Minikube, measured and recorded in 7.3.
- **Depends on** `serve-on-minikube`.
