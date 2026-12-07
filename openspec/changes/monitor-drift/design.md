# Design

## Context

- After `serve-on-minikube`:
  - the ML service (`serving/ml_app.py`) serves `excess_return_quantiles@champion` from the in-cluster MLflow, and the LLM service serves `/ask`;
  - both expose `/metrics`;
  - images are built inside Minikube and tagged with the commit;
  - manifests live in `deploy/k8s/`, and `make up` brings everything up.
- **The champion.** v9, the momentum baseline: it puts a row into one of 5 buckets by `ret_12m` and returns that bucket's training quantiles. Other features do not change its output. v10 (LightGBM) uses all 13.
- **Data versions.** The champion's `data_version` tag is `gold.features@v10;silver.prices@v14`. The split is in `configs/train.yml`:
  - train 2010–2021;
  - validation 2022-01 to 2023-06;
  - test 2023-07 to 2026-04-18.
- **Labels.** `model/dataset.py` `excess_return_labels` computes them from prices: the forward 126-day return of the stock minus SPY. `split_by_time` purges each period.
- **Export precedent.** `scripts/export_forecasts.py` reads Delta tables from the laptop through the statement execution API on the workspace SQL warehouse.
- **Memory.** About 1.5 GB of the 4 GB Minikube is left after serving (serve-on-minikube, design Decision 10).

## Goals / Non-Goals

**Goals:**
- Each item of Lab 4 parts 4–5 with its proof: two windows on the dashboard, an injected shift crossing a measured threshold, a Telegram message.
- The two lessons in the lab notes made explicit: freshness is alerted on the data, and the threshold names its consumer.
- Nothing in the monitoring path uses Databricks after the one-off export.

**Non-Goals:**
- The stretch goal (alert triggers a retrain or rollback) is left for a possible later change.
- No drift monitoring of the LLM service's questions (text drift). Its operational metrics (refusals, unknown citations, tokens, latency) are scraped and shown, but not alerted on.
- No Helm or `kube-prometheus-stack`: too heavy for 4 GB.
- No Alertmanager high availability, no Grafana authentication beyond the default admin login (local cluster).

## Decisions

**1. Request log: JSON Lines on a PVC, written by the service.**
- `ml_app.py` appends one line per served row to `/data/requests/YYYY-MM-DD.jsonl` on the PVC `request-log` (ReadWriteOnce on Minikube's single node; the CronJob mounts it read-only). A process lock guards the append.
- The fields are as in the `model-serving` delta.
- Counters `request_log_rows_written_total` and `request_log_errors_total`.
- A failed write does not fail the prediction (the analyst still gets an answer), but it is counted and alerted on (Decision 7).
- Alternatives:
  - SQLite: a single-writer lock and no gain at this volume;
  - stdout scraped by a log stack: one more component in 4 GB.

**2. Reference and replay data: exported once, kept out of git.**

`make export-monitoring` (laptop) reads the champion's `data_version` tag and runs two statements on the SQL warehouse:
- `gold.features VERSION AS OF <n>` for `feature_version = v2`, train period plus test period;
- `silver.prices VERSION AS OF <m>` from the start of training to the end of the test period plus 9 months (adjusted close of the 100 stocks and SPY). The training rows need their labels too, so that `split_by_time` purges the reference exactly as training did.

Locally:
- **labels:** `excess_return_labels` (the tested training code, not new SQL);
- **reference:** `split_by_time`, then a sample of 5,000 training rows with seed 42;
- **replay set:** the validation and test rows with their labels, with a column `period` (the calibration measured both, Decision 6).

Files:
- `.cache/monitoring/reference.parquet`, plus `reference.json` (table versions, period, uc model version, seed, rows);
- `.cache/monitoring/replay.parquet` (features and `label`);
- `.cache/monitoring/labels.parquet` (`ticker`, `as_of`, `label`), the label store.

`make up` copies them into the PVC `monitoring-data` through a short-lived helper pod (`kubectl cp`).

Alternatives:
- Committing the data: the Yahoo terms forbid it.
- A Databricks job writing to a Volume: more compute than one warehouse session.
- Logging the reference at training time: needs retraining v9 (quota) and is left as a future improvement for new versions.

**3. "Labels arrive" via a label store.**
- The replay rows are 2023-07 to 2026-04. All their 126-day labels matured by 2026-11, so they are realistic matured labels.
- The service never sees the label: it is not a request field.
- The drift job joins the window to `labels.parquet` on (`ticker`, `as_of`), and only rows whose `label_end` is before the job time count.

This reproduces delayed labels without waiting six months. Lab question "labels arrive two weeks late" is answered by the label-free rows of the dashboard.

**4. Drift job: CronJob, its own image, Evidently.**
- `deploy/monitor.Dockerfile`: the base, the package, and the `monitoring` group with a pinned `evidently` version, tagged with the commit like the services.
- `CronJob drift-monitor`: `schedule: "*/10 * * * *"`, `concurrencyPolicy: Forbid`, `startingDeadlineSeconds: 300`, memory limit 768 Mi. `WINDOW_MINUTES=10` and `MIN_ROWS=100` come from a ConfigMap.

Steps of `monitoring/drift.py`:
1. Read the window records (Decision 1) and the reference.
2. Stop early, pushing only the counts, when there are fewer than `MIN_ROWS` rows.
3. Load the champion by alias from the in-cluster MLflow, and predict the reference rows once per model version (cached in the PVC). This gives prediction drift against what the same model predicts on its own training data.
4. Run Evidently `Report([DataDriftPreset(columns=FEATURES)])` with `sector` as categorical, pinned to `num_method="wasserstein"` and `cat_method="jensenshannon"` (Evidently's own defaults for a reference above 1,000 rows). The drift score of a column is a distance: 0 means no drift, and Evidently flags a column at 0.1. KS p-values were the first plan; the calibration (Decision 6) showed that KS barely sees a scale shift. Run a second report on the columns `q0.5` and `width_10_90`.
5. Compute coverage per quantile and the mean pinball loss on labeled rows (`model/metrics.py`).
6. Push to the Pushgateway (Decision 5), and log the HTML report and metrics as a run in the in-cluster experiment `drift_monitoring` with the window bounds and the model versions.

Rejected:
- Alibi Detect or Deequ: the course accepts them, but Evidently is the reference and has the per-column report.
- Computing KS with SciPy directly: loses the report and the share of drifted columns the lab asks about.

**5. Metrics names** (Pushgateway job `drift_monitor`, overwritten each run, scraped every 15 s):

| Metric | Labels |
| --- | --- |
| `drift_feature_score` (Wasserstein distance, normed by the reference std), `drift_feature_detected` (0/1, Evidently's 0.1) | `feature` |
| `drift_share` | – |
| `drift_prediction_score` | `column` = `q0.5` \| `width_10_90` |
| `drift_window_rows`, `drift_labeled_rows` | – |
| `drift_coverage` | `quantile` |
| `drift_pinball_mean` | – |
| `drift_window_end_timestamp_seconds`, `drift_job_last_success_timestamp_seconds` | – |
| `drift_model_uc_version` | – |

**6. Threshold chosen from measurement, on the consumer's feature.**

`scripts/calibrate_threshold.py` (laptop, the `monitoring` group, the exported files):
1. Draw 200 clean windows of 300 rows from the replay set.
2. Draw 200 shifted windows: the same, with `ret_12m` × 1.5 in a random 30% of rows.
3. Run the same Evidently test as the job, and write the distribution of the `ret_12m` p-value for both.

The threshold is the cut that keeps the clean false-alarm rate at or below 5% per window. The paragraph in 6.6 reports the detection rate at that cut on shifted windows.

**Measured (eval/drift_calibration.json), and what changed.**
- KS on windows of 300 rows: at a 5% false-alarm rate it detected 5.5% of shifted windows. The clean test windows already have small p-values (median 0.065), because the test period differs from 2010–2021.
- The validation period (2022–2023) is worse as a clean set: its own windows sit far from the reference (Wasserstein 95th percentile 0.417 at 1,000 rows; with KS every window drifted). So the second fallback applies: the threshold is set on the clean test-period distribution, and 6.6 states that the market has drifted since training.
- Wasserstein, the same windows: detection 58% (300 rows), 88.5% (1,000), 99.5% (2,000) at 5% false alarms. Rule: the smallest window with at least 90% detection, so that a miss costs one more window, and two misses in a row are about 1% likely. Result: **windows of 2,000 rows, threshold 0.12**, measured false-alarm rate 5.0%, detection 99.5%.
- The window size of 300 in Decision 10 and the scripts became 2,000 (100 requests of 20 rows); `MIN_ROWS` stays 100 for the report, and `Ret12mDrift` requires at least 2,000 rows, because the same cut gives 22.5% false alarms at 1,000 rows.

**A known complication, to be measured first:** the test period itself differs from 2010–2021 (the regime change behind the missed q10 coverage, design.md 7.2). Clean test windows may already show `ret_12m` drift against the reference, which is a real finding, not noise. If the clean false-alarm rate is high at every reasonable cut, the clean batch is taken from the 2022–2023 validation period instead (also held out). If even that drifts, the threshold is set on the clean distribution observed and the paragraph states that the market has drifted since training. The calibration output decides; the choice is documented.

Why `ret_12m` and not the drifted share:
- v9's output depends only on `ret_12m`;
- a 30% shift of one feature leaves the share of drifted columns at 1/13, far below Evidently's 0.5 default;
- the share and the other features stay on the dashboard for v10 and future champions.

**7. Alert rules** (`deploy/k8s/monitoring/rules.yml`):

| Alert | Expression (sketch) | For |
| --- | --- | --- |
| `Ret12mDrift` | `drift_feature_score{feature="ret_12m"} > 0.12 and drift_window_rows >= 2000`, and a run in the last 15 min (the Pushgateway keeps old values) | 0m (one window) |
| `DriftWindowEmpty` | `increase(ml_predict_rows_total[30m]) > 0 and max_over_time(drift_window_rows[30m]) == 0` | 10m |
| `RequestLogWriteErrors` | `increase(request_log_errors_total[10m]) > 0` | 0m |
| `DriftJobStale` | `time() - drift_job_last_success_timestamp_seconds > 1800` | 1m |
| `DriftJobMissing` | `absent(drift_job_last_success_timestamp_seconds)` (Pushgateway restarted) | 30m |
| `MlServiceErrors` | 5xx share of `/predict` > 1% over 10m | 10m |
| `MlServiceLatencyP95` | `histogram_quantile(0.95, …) > 0.5` | 10m |
| `CoverageOff` | `abs(drift_coverage - quantile) > 0.05 and drift_labeled_rows >= 100` | 0m |

`DriftWindowEmpty` is the answer to "the job succeeded for three days and the window was empty": it compares the data with the traffic, not the job status.

**8. Delivery: Alertmanager → Telegram.**
- Alertmanager has a built-in `telegram_configs` receiver.
- `make up` renders `alertmanager.yml` from a template with `TELEGRAM_CHAT_ID`, and the token goes to the file of the Secret `telegram` (`bot_token_file`).
- The values come from the environment or the git-ignored `.env`. Without them, `make up` deploys Alertmanager with a null receiver and prints a warning, so a reviewer without a bot still gets the whole system up.
- The message template has the alert name, the value, the threshold and the Grafana URL (port-forward address).
- `send_resolved: true`, `group_wait: 30s`.

Alternatives:
- Email: SMTP credentials of a personal account in the cluster.
- Grafana alerting: a second rule engine next to Prometheus.

**9. Prometheus, Pushgateway, Grafana as plain manifests.** Official images, pinned versions, in `deploy/k8s/monitoring/` and included by the kustomization:

| Component | Setup | Memory limit |
| --- | --- | --- |
| Prometheus | scrapes `ml-service`, `llm-service` (static targets by service DNS), Pushgateway (`honor_labels: true`) and itself; `--storage.tsdb.retention.time=2d` | 384 Mi |
| Pushgateway | – | 64 Mi |
| Alertmanager | – | 64 Mi |
| Grafana | datasource and the dashboard JSON provisioned from ConfigMaps | 384 Mi (256 Mi planned; 229 Mi measured at rest) |

Dashboard rows:
1. Drift: `ret_12m` score with the threshold line, drifted share, prediction drift, window rows.
2. Quality: coverage per quantile and pinball, when labeled.
3. Services: request rate, p95 latency and error rate of both services, and LLM refusals and tokens.

**10. Replay and injection.**

`scripts/replay.py --batch clean|shifted --rows 2000 --feature ret_12m --factor 1.5 --fraction 0.3 --seed 42` (rows default to the calibrated window):
- draws rows of the test period from `replay.parquet`; both batches draw the same seeded rows, so the two windows differ only by the injected shift;
- for `shifted`, multiplies `ret_12m` by 1.5 in a seeded 30% of rows with pandas (`DataFrame.sample`);
- posts in requests of 20 rows to `/predict` through the port-forward;
- writes the sent rows and the shifted row ids to `.cache/monitoring/replay_<batch>_<ts>.parquet` as the record of the injection.

Demo order:
1. a clean batch;
2. wait for a job run (or `kubectl create job --from=cronjob/drift-monitor` to save time);
3. a shifted batch;
4. the next run;
5. the alert arrives.

Badgers is not added: one scaled feature is the pandas one-liner the lab allows, and it keeps one dependency fewer. That is the documented choice.

**11. Human in the loop (design.md 5.5) and runbook.** The receiver is the author, as on-call ML engineer, in the Telegram chat. The first ten minutes:
1. Open the dashboard and the drift run in the in-cluster MLflow.
2. Check `drift_window_rows` and the request log for a broken client (all values null or equal) versus a real shift.
3. Compare the affected feature with the source tables in Databricks.
4. Decide: a data bug, fix upstream; a regime change, open a retraining review (5.5). Nothing is promoted automatically.

The runbook is in design.md 5.5 and linked from the alert message.

## Risks / Trade-offs

- **[The held-out period already drifts against the 2010–2021 reference]** → Measured first (Decision 6), with the documented fallback. A drift that the system flags on real data is itself evidence for 7.3.
- **[Memory: serving plus the monitoring stack plus a running job is close to 4 GB]** → The limits in Decision 9. `kubectl top` is recorded. If needed, the LLM service is scaled to 0 during the drift demo, and 6.7 states the priority (the ML service and monitoring over the LLM service).
- **[A drift score depends on the window size]** → The calibration measured 300, 1,000 and 2,000 rows; the alert requires the calibrated size (2,000), and the paragraph states that the threshold is tied to it.
- **[Pushgateway keeps the last value when the job stops]** → `DriftJobStale` uses the completion timestamp, not the value.
- **[A reviewer has no Telegram bot]** → The null receiver and the warning (Decision 8); the README shows the message received.
- **[The ReadWriteOnce PVC shared by the service and the CronJob]** → On a single-node Minikube both pods run on the same node. This is documented as a local-only simplification, and the managed equivalent (object storage) is named in 6.2.

## Migration Plan

- This adds manifests and a log volume. Existing services keep working; the request log starts with the first request after deploy.
- Rollback: remove `deploy/k8s/monitoring` from the kustomization and redeploy. The request log can stay.
