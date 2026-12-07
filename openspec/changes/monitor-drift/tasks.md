# Tasks

## 1. Monitoring data

- [x] 1.1 Add the dependency group `monitoring` with a pinned `evidently`. Verify that `uv sync --group monitoring` installs it and `make setup` (CI) does not.
- [x] 1.2 Write `scripts/export_monitoring.py` and `make export-monitoring` (design Decision 2): read the champion's `data_version`, run two statements on the SQL warehouse, compute the labels with `excess_return_labels` and the split with `split_by_time`, and write `reference.parquet` and `.json`, `replay.parquet` and `labels.parquet` to `.cache/monitoring/`. Add a test of the local part (sampling, the label join, the metadata) on synthetic prices. Verify that `make test` passes, and that the real export prints the row counts and the table versions equal to the v9 tags.

## 2. Threshold calibration

- [x] 2.1 Write `monitoring/drift.py` as pure functions: window selection by time, the Evidently data and prediction reports into a flat dict of metrics, coverage and pinball on labeled rows. Add tests on synthetic frames:
  - window bounds are exclusive and inclusive as in the spec;
  - a scaled column is detected and an unchanged one is not;
  - a window below `MIN_ROWS` gives only the counts;
  - coverage matches hand-computed values.

  Verify that `make test` passes.
- [x] 2.2 Write `scripts/calibrate_threshold.py` (design Decision 6) and run it: 200 clean and 200 shifted windows per window size (300, 1,000, 2,000 rows). Verify that it writes the p-value distributions and the false-alarm and detection rates per cut. Choose the threshold, and the clean period if the fallback applies, and record both in design.md 6.6 with the numbers.

## 3. Request log

- [x] 3.1 Add the request log to `serving/ml_app.py` (design Decision 1) with the written and error counters and a `ml_predict_rows_total` counter. Add tests:
  - a 20-row request gives 20 lines with one request id;
  - an unwritable directory still returns predictions and increments the error counter.

  Verify that `make test` passes.

## 4. Drift job in the cluster

- [x] 4.1 Write `monitoring/push.py` (the metric names of design Decision 5) and the job entry point (read the window, load the champion, cache the reference predictions per model version, push, log the run to the in-cluster MLflow). Add a test with a fake Pushgateway registry that every metric name of Decision 5 is pushed. Verify that `make test` passes.
- [x] 4.2 Write `deploy/monitor.Dockerfile`, add it to `make images` with the commit tag, and write `deploy/k8s/monitoring/` for the PVCs `request-log` and `monitoring-data`, the CronJob and its ConfigMap. Extend `make up` to copy `.cache/monitoring/` into the PVC. Verify that a manual `kubectl create job --from=cronjob/drift-monitor` completes, that the Pushgateway shows the metrics, and that the in-cluster MLflow has a `drift_monitoring` run with the HTML report.

## 5. Metrics, dashboard and alerts

- [x] 5.1 Write the Prometheus, Pushgateway and Grafana manifests with the provisioned datasource and dashboard (design Decision 9). Verify that Prometheus **Status → Targets** shows both services and the Pushgateway up, and that the Grafana dashboard loads with data.
- [x] 5.2 Write `rules.yml` (design Decision 7, with the threshold from 2.2) and the Alertmanager manifests with the Telegram receiver rendered from `.env`, or the null receiver with a warning (design Decision 8). Add a `promtool check rules` step to `make up` (run in the Prometheus image). Verify that the rules load, and that a test alert sent with `amtool` arrives in Telegram.
- [x] 5.3 Create the bot with @BotFather, put `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` into `.env` (git-ignored), and run `make up`. Verify that `git grep` finds neither value.

## 6. Injection and proofs

- [x] 6.1 Write `scripts/replay.py` (design Decision 10) with a test that `shifted` changes exactly the seeded 30% of `ret_12m` by ×1.5 and nothing else. Verify that `make test` passes.
- [x] 6.2 Run the demo: a clean batch, a job run, a shifted batch, a job run. Verify, and keep the evidence:
  - the `ret_12m` score crosses the threshold only in the shifted window;
  - `Ret12mDrift` fires;
  - the Telegram message arrives (screenshot);
  - the Grafana dashboard shows both windows for the drift score and the request rate (screenshot into `docs/img/`).
- [x] 6.3 Prove the freshness alerts. Suspend the CronJob for 30 minutes, then make the request log unwritable while replaying. Verify that `DriftJobStale` and `DriftWindowEmpty` (or `RequestLogWriteErrors`) fire, keep the messages, and restore both.
- [x] 6.4 Record `kubectl get pods,svc` with both services, MLflow and every monitoring component ready, and `kubectl top pods`. Verify that it is kept for the README and 7.3.

## 7. Documentation

- [x] 7.1 Update design.md:
  - 5.5: the receiver, the first ten minutes, who approves a promotion;
  - 6.1: the drift-to-action diagram with our names;
  - 6.6: the table of metrics, thresholds, schedule and channel, plus the threshold paragraph from 2.2;
  - 6.7: monitoring cost, and which component gets memory priority;
  - 6.9: the risks of design Risks;
  - 7.3: the monitoring results with the two windows, the injected shift and its fraction, the alert received, and the memory;
  - 7.5.

  Verify that every number equals the recorded evidence.
- [x] 7.2 Add a README section "Monitoring and drift (Lab 4)": `make export-monitoring`, the replay commands, the dashboard and Telegram screenshots, the injected shift. Add the scorecard rows "Monitoring scheduled" and "Drift signal reaches a human". Verify that the commands run as written and the image links resolve.

## 8. Integration

- [x] 8.1 From a clean clone with `.env` filled, run `make up`, then `make export-monitoring` if `.cache/monitoring` is absent. Verify that every pod is ready and the smoke request passes, and record the total time in the README. Run `make lint format-check test` and `openspec validate monitor-drift --strict`. Open a PR without Claude attribution. Verify that CI is green.

## Workflow follow-up

- Apply after `serve-on-minikube` is merged.
- After the merge: tag `lab-4` on `main` and send the repository link; archive the change.
- Optional stretch: a later change in which `Ret12mDrift` triggers a retrain of the baseline on the current window or a rollback of the alias.
