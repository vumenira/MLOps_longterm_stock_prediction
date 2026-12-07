# drift-alerting Specification

## Purpose

Turns monitoring numbers into a message a person receives: alert rules with justified thresholds, freshness checks that catch a silent pipeline, and delivery to the on-call channel.

## Requirements

### Requirement: Drift alert on the consumer's feature
An alert SHALL fire when the drift score of `ret_12m`, the only input of the momentum champion, crosses a threshold chosen from measured clean and shifted windows, in a window that has at least the number of rows the threshold was calibrated on.

#### Scenario: Injected shift
- **WHEN** a replayed batch with `ret_12m` multiplied by 1.5 in 30% of its rows fills a window
- **THEN** the drift score crosses the threshold and the alert fires

#### Scenario: Clean batch
- **WHEN** a window holds unchanged held-out rows
- **THEN** the alert does not fire

### Requirement: Threshold is justified in writing
The design document SHALL state the threshold value, the consumer it protects, the false-alarm rate measured on clean windows and accepted, and the cost of a missed drift.

#### Scenario: Reviewer checks the threshold
- **WHEN** a reviewer reads the monitoring section
- **THEN** they find one paragraph with the value, the measured false-alarm and detection rates, the consumer and the costs

### Requirement: Freshness alerts on the data, not the job status
An alert SHALL fire when the ML service has served requests but the drift windows hold no rows, and another when the drift job has not pushed results for longer than three schedule intervals.

#### Scenario: Services write nowhere
- **WHEN** requests are served for 30 minutes while every window reports zero rows
- **THEN** the empty-window alert fires

#### Scenario: Job stopped
- **WHEN** the CronJob is suspended for 30 minutes
- **THEN** the stale-job alert fires

### Requirement: Service and quality alerts
Alerts SHALL fire when the ML service error rate exceeds 1% or its p95 latency exceeds the 6.6 threshold over 10 minutes, and when any quantile's coverage on matured labels differs from nominal by more than 5 points over at least the minimum number of labeled rows.

#### Scenario: Coverage off
- **WHEN** 20% of labeled rows fall below the predicted 10th percentile over 300 labeled rows
- **THEN** the coverage alert fires for q10

### Requirement: Alert delivered to a person
Firing and resolved alerts SHALL be delivered to the on-call person's Telegram chat with the alert name, the metric value, the threshold and a link to the dashboard; the bot token and chat id SHALL come from a Secret.

#### Scenario: Alert received
- **WHEN** the drift alert fires
- **THEN** a Telegram message with the alert name, the `ret_12m` drift score and the threshold arrives in the configured chat
