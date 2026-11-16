# Design document: 6-month stock excess-return quantile forecasting

Status: living document. It was first written in Lab 1, before I had hands-on experience with the stack, and it is revised during every lab as I learn what works better. Each revision is a normal git commit, so `git log -p docs/design.md` shows how and why the design changed. Items marked **Assumption** are decisions made without full information; later labs confirm or revise them. A short changelog is kept in section 7.5.

## 1 Overview

Investors with a holding period of months need an estimate of a stock's return and of its uncertainty, not a single up/down label. This system ingests daily prices and SEC filings for about 500 large US stocks and predicts five quantiles (10/25/50/75/90) of each stock's 6-month return relative to the S&P 500. Predictions are produced on a schedule, served through an API with the top feature contributions, and monitored for drift and calibration. The desired outcome is a reproducible, observable system whose forecasts are better calibrated than a simple momentum baseline.

## 2 Motivation

- **Who consumes the predictions:** a portfolio analyst (for the course, the author) who builds a watch-list from the forecast distributions. **Assumption:** a single human consumer, no automated trading.
- **How often:** the horizon is 6 months, so a daily refresh is sufficient. Features change slowly; filings arrive about four times a year per company.
- **Why not a notebook:** the inputs change daily and filings arrive irregularly, labels mature 6 months late, the model degrades as market regimes change, and the analyst needs the same answer tomorrow as the pipeline gave today, with a record of which data and model version produced it.
- **What happens when predictions are wrong:** the analyst takes a position that underperforms. The cost is financial and diffuse (a wrong forecast is not a crash), but a confidently wrong forecast, with a narrow interval that misses, is the worst case. This is why calibration is a first-class metric (section 3).

## 3 Success metrics

| Layer | Metric | Target |
| --- | --- | --- |
| Business / decision | Realized 6-month excess return of the top-decile stocks ranked by predicted median, versus the universe average, on matured predictions | > 0 over rolling 12 months. **Assumption:** noisy and may well not hold; reported honestly, not optimized. |
| Model (optimization) | Mean pinball loss across the five quantiles on the time-based holdout | Lower than the baseline's pinball loss on the same holdout |
| Model (satisficing) | Empirical coverage of each quantile (share of realized returns below the q-th prediction) | Within ±5 percentage points of q on the holdout and on matured live predictions |
| System | Freshness: predictions for every ticker computed from data at most 1 trading day old | 99% of trading days |
| System | p95 latency of the online prediction endpoint | < 500 ms p95 including top-3 feature contributions. **Assumption.** |
| System | Availability of the prediction API | 99% monthly. **Assumption:** single analyst consumer, local deployment. |

The optimization metric is pinball loss (the one to minimize); coverage, latency and freshness are satisficing metrics (thresholds to meet).

## 4 Requirements and constraints

### Functional

- **Inputs:** a ticker (or the list of all tickers) and an as-of date, defaulting to the latest. The online endpoint also accepts a full feature vector instead of a ticker. This makes the endpoint usable by an agent (Lab 5) and lets the drift test in Lab 4 send shifted rows through it.
- **Outputs:** five quantiles of the 6-month excess return, the derived P(outperform), the model version, the data version, and the top-3 SHAP feature contributions.
- **Who calls:** the analyst's dashboard or notebook over HTTP (online), and the daily batch job that writes predictions for the full universe to the Delta table `gold.predictions` (batch).
- **What is returned:** JSON for online requests; a table of predictions with timestamps for batch.

### Non-functional (one row per category)

| Category | Requirement |
| --- | --- |
| Freshness | Price data at most 1 trading day old at scoring time; fundamentals as of the latest filing, which can be up to about 3 months old (stated in the response). |
| Latency and throughput | Online p95 < 500 ms; about 1 request/s peak (**Assumption**, one consumer). Batch scoring of 500 tickers in < 10 minutes. |
| Availability and fallback | 99% monthly. If the model or the feature lookup is unavailable, the endpoint returns the baseline (12-month momentum quantiles), flagged `fallback: true`. |
| Reproducibility | Every prediction is traceable to a git commit, a data version (the Delta version of the feature table it was built from) and a model version in the Unity Catalog registry. A clean clone reproduces the local environment with `make setup` and the Databricks jobs with `databricks bundle deploy`. |
| Adaptability (new data and new models) | New daily prices and filings are ingested incrementally; a retrain is triggered by coverage or drift thresholds (section 5.5) and at least once every 3 months. A new model is promoted only after beating the champion on the same holdout. |
| Observability without ground truth | Labels arrive 6 months late, so for 6 months only label-free signals are available: feature drift, prediction-distribution drift, interval width, share of quantile crossings, pipeline freshness. Coverage is computed only on matured predictions. |
| Cost and resource ceilings | 0 USD: Databricks Free Edition (serverless, no GPU, daily fair-usage quota). The laptop runs only the secondary Minikube copy (4 GB). A paid-tier estimate is in section 6.7 and should stay under about 300 USD per month (**Assumption**). |

### In scope

- Quantile forecasts of 6-month excess return for a universe of about 500 current S&P 500 constituents.
- Scheduled ingestion, data versioning, training, tracking, registry, batch and online serving, monitoring.
- In later labs: an LLM component over company filings (Lab 3) and an agent (Lab 5).

### Out of scope

- 1–5 year horizons (labels arrive too late to monitor or to hold out; see 7.1).
- Trading execution, portfolio optimization, transaction costs, position sizing.
- Intraday data and streaming ingestion.
- Non-US stocks, other asset classes.

## 5 Data and ML

### 5.1 Problem statement

**Framing:** probabilistic forecasting by quantile regression. For each stock and as-of date *t*, predict the quantiles q ∈ {0.10, 0.25, 0.50, 0.75, 0.90} of the excess return over the next 126 trading days, where excess return = stock total return − S&P 500 total return over the same window. P(outperform) is derived by interpolating the predicted quantiles at 0.

**Rejected framing:** binary classification (outperform / underperform). It discards the size of the move and gives no uncertainty, so the analyst cannot tell a confident +1% from a wild +1% expectation; its single probability also cannot be checked for calibration of the spread. Another rejected framing, absolute price forecasting, is dominated by market-wide moves and is non-stationary.

### 5.2 Data

- **Sources:**
  - Daily OHLCV, adjusted close and the S&P 500 index (`^GSPC`) from Yahoo Finance (chart API, via `yfinance`). Reachability checked on 2026-10-18; history for AAPL starts in 1980. Fallback source: Stooq. **Risk:** Yahoo's API is unofficial and can change without notice.
  - Company filings (10-K, 10-Q) and XBRL fundamentals from SEC EDGAR (`data.sec.gov`), free and official; requires a descriptive User-Agent.
  - Universe: current S&P 500 constituents list. **Assumption:** using today's constituents introduces survivorship bias (see 6.9).
- **Arrival pattern:** prices daily after market close; filings irregular (about 4 per company per year). Batches are by date, so Lab 2 can ingest "the next month" and Lab 4 can inject drift.
- **Labels and their delay:** the label for a prediction made on date *t* is the realized excess return up to *t* + 126 trading days. It becomes available **6 months after the prediction**. The most recent 6 months of predictions are unlabeled by definition.
- **Training time versus serving time:** at training time, the full price history up to the label's maturity is available, and fundamentals as they were published (by filing date). At serving time, only data up to the as-of date exists, and the label does not.
- **Checklist justification (step 1):**
  - *Time axis:* yes, daily timestamps for prices, and filing dates for fundamentals.
  - *Enough history to hold out a period:* prices from about 2000 onwards (about 26 years, **Assumption** of the cut-off); the holdout is the most recent period with matured labels (see 5.4).
  - *Labels with a known arrival delay:* 6 months, stated above; it drives the monitoring design.
  - *Text surface or documented corpus:* the 10-K and 10-Q filings of the same companies on EDGAR (risk factors and MD&A sections) are the corpus for Lab 3.

### 5.3 Techniques

- **Baseline:** a rule, 12-month momentum. The five quantiles are the empirical quantiles of the historical excess returns of stocks in the same momentum bucket, computed on the training period only. A trivial second baseline: the unconditional quantiles of the training period (always predict the same distribution). **Would the baseline qualify as a production model?** Possibly: if the candidate does not beat it on pinball loss on the holdout, the baseline stays in production. This is checked by comparing both on the same holdout and on matured live predictions.
- **Candidate:** gradient-boosted trees (LightGBM), one model per quantile with the quantile objective.
- **Second candidate (challenger, after Lab 2):** a quantile neural network that outputs all five quantiles at once, trained on the sum of the five pinball losses. Literature suggests it can beat tree models on stock return quantiles (to be verified against the paper's setup). Trade-offs: more sensitive to feature scaling and random seeds, and slower, approximate explanations (no exact TreeSHAP), which affects the latency budget in 6.3. It enters only through the comparison rule in 5.4: it is promoted only if it beats LightGBM on pinball loss with coverage within ±5 points.
- **Features** (and the source of their value at serving time):

| Feature | Serving-time source |
| --- | --- |
| Return over 1, 3, 6, 12 months | Yahoo adjusted close, up to the as-of date (latest row of `gold.features`, refreshed by the daily job) |
| 60-day realized volatility; 12-month max drawdown | Yahoo adjusted close, computed by the pipeline |
| Return relative to the S&P 500 over 3, 12 months | Yahoo stock and `^GSPC` prices |
| Dollar volume (20-day average) | Yahoo volume × price |
| Price / earnings (trailing), price / book | Latest EDGAR XBRL filing available on the as-of date × current price |
| Revenue growth (year over year), net margin | Latest EDGAR XBRL filing available on the as-of date |
| Sector (categorical) | Static reference table from the constituents list |

**Training-serving skew (named):** the EDGAR "company facts" API returns values that include later restatements. Training on those would use numbers the market did not have at the time. The pipeline therefore keeps the value as first filed, with its filing date, and the as-of join uses only filings with a filing date ≤ the as-of date. Price-based features are computed the same way offline and online, from the same code.

### 5.4 Experimentation and validation

- **Split:** by time, never random. Random splitting leaks future market regimes into training and, because 6-month windows of neighboring dates overlap, leaks labels. **Assumption (dates to confirm in Lab 2):** train on as-of dates up to 2021-12-31; validation 2022-01-01 to 2023-06-30; final test 2023-07-01 to 2026-04-18, the latest date whose label has matured (today is 2026-10-18).
- **Purge:** training rows whose 126-day label window overlaps the start of the validation or test period are dropped (a gap of 6 months at each boundary).
- **Offline metric:** mean pinball loss over the five quantiles, plus per-quantile coverage and the mean interval width. Reported per calendar year to expose regime dependence.
- **Comparing a new model with the current one:** both are evaluated on the same fixed holdout and on the matured live predictions; the new one must have lower pinball loss **and** coverage within ±5 points of nominal. Results are logged in MLflow. **Assumption:** a second criterion, no worse than the champion in the most recent year, to catch a model that only wins on old data.

### 5.5 Human in the loop

- **Drift alert:** the author (acting as the on-call ML engineer) reviews the Evidently report and the alert, decides whether the drift is a data problem (broken source, schema change) or a real regime change, and triggers or skips a retrain.
- **Model promotion:** a candidate that passes the automatic comparison (5.4) is registered in the Unity Catalog model registry with the alias `challenger`. The author reviews the global SHAP importance against the champion's and the coverage table, and moves the alias `champion` by hand. Nothing is promoted automatically.
- **Override:** the author can pin the alias `champion` to an older version, or force `fallback: true` (baseline) for all requests, with one command. An override is recorded as a tag on the model version, with a reason. **Assumption:** a single reviewer, so no second approval.

## 6 Architecture and operations

### 6.1 High-level design

**Platform decision (Lab 2).** The whole system runs on **Databricks Free Edition**: data, training, the registry, batch and online serving, and monitoring. Online predictions come from a Databricks Model Serving endpoint. In addition, for learning (Lab 4), the same model is served by a **Docker container on Minikube**, which loads it from the Databricks registry by the same alias. This copy is a secondary deployment, and the system does not depend on it. All code lives in git. All Databricks jobs are defined as code in a Databricks Asset Bundle (`databricks.yml`) and deployed with `databricks bundle deploy`. The business logic in `src/` is plain Python (pandas, LightGBM) and does not depend on the platform, so it can be tested locally and in CI. Why: one person cannot operate the ~8 self-hosted services of the course reference stack, while Databricks provides storage, versioning, orchestration, tracking, the registry and lineage as one integrated platform. The rejected alternatives are listed in 7.1. A spike on 2026-11-16 confirmed that serverless compute on Free Edition can reach `query1.finance.yahoo.com` and `data.sec.gov`, and that `lightgbm` and `yfinance` install from PyPI.

All three diagrams use the component names from section 6.2.

#### System context

```mermaid
flowchart LR
    YF["Yahoo Finance<br/>(prices, S&P 500 index)"]
    SEC["SEC EDGAR<br/>(filings, XBRL facts)"]
    CL["Constituents list<br/>(S&P 500 tickers, sectors)"]
    LBL["Label source<br/>(Yahoo prices, 126 trading days later)"]
    SYS["<b>Stock quantile forecast system</b><br/>ingests, trains, serves, monitors"]
    AN["Portfolio analyst<br/>(dashboard, notebook)"]
    ML["ML engineer on call<br/>(email)"]

    YF -- "daily prices" --> SYS
    SEC -- "filings, fundamentals" --> SYS
    CL -- "universe, sectors" --> SYS
    LBL -- "realized excess returns (6 months late)" --> SYS
    SYS -- "quantile forecasts, top-3 features" --> AN
    SYS -- "drift and calibration alerts" --> ML
```

#### Data flow (medallion layers)

```mermaid
flowchart TB
    VP(("VERSION POINT<br/>Delta table version<br/>+ raw file checksums"))
    QG(("QUALITY GATE<br/>quality_check task:<br/>schema, nulls, ranges, row count"))

    subgraph DBX["Databricks Free Edition (Unity Catalog: catalog stocks)"]
        subgraph BRONZE["Bronze: raw"]
            ING["Lakeflow Job tasks extract, validate<br/>raw JSON/CSV in UC Volume, per batch<br/>bronze.prices, bronze.filings (Delta)"]
        end
        subgraph SILVER["Silver: clean"]
            PRE["tasks transform, load<br/>typed rows, adjusted prices, filings as first filed<br/>MERGE by (ticker, date): rerun-safe"]
        end
        subgraph GOLD["Gold: features"]
            FT["build_features task<br/>gold.features: one row per ticker per date,<br/>feature_version, point-in-time join by filing date<br/>(Feature Engineering in UC)"]
        end
        TRN["Training job: baseline + LightGBM quantile models,<br/>time-based split, MLflow tracking"]
        REG["Unity Catalog model registry<br/>stocks.models.excess_return_quantiles<br/>aliases champion / challenger"]
        BT["Batch scoring job, daily<br/>gold.predictions"]
        RT["Model Serving endpoint (CPU)<br/>serves champion, online requests"]
        MON["Monitoring job: Evidently drift, interval width,<br/>coverage on matured labels -> Delta, AI/BI dashboard,<br/>SQL alert by email"]
    end
    subgraph K8S["Minikube: secondary copy for learning (Lab 4)"]
        K8["FastAPI in Docker<br/>loads champion by alias"]
        PRM["Prometheus + Grafana<br/>latency, errors, requests"]
    end
    CON["Consumer: portfolio analyst"]

    ING --> VP --> PRE --> QG --> FT
    FT -- "TRAINING PATH (point-in-time training set)" --> TRN
    TRN -- "evaluate, register with data version + commit" --> REG
    REG -- "by alias" --> BT
    REG -- "by alias" --> RT
    REG -. "by alias (token in a K8s Secret)" .-> K8
    FT -- "SERVING PATH (latest features per ticker)" --> RT
    FT --> BT
    BT --> CON
    RT --> CON
    RT -- "request log: features, prediction" --> MON
    BT -- "predictions" --> MON
    K8 -- "/metrics" --> PRM
    ING -- "labels: prices 6 months later" --> MON
    MON -- "trigger retraining review" --> TRN
```

Marks on the diagram:
- The **version point** is after ingestion. Every batch is a new version of the bronze Delta tables (Delta time travel). The data version identifier logged with each training run is the version of the gold feature table it read, and that version can be traced back to the bronze versions.
- The **quality gate** sits between silver and gold. A failing check raises an error, which fails the job run and stops the batch before it reaches the features.
- The **training path** reads a point-in-time training set from the gold feature table. The **serving path** reads the latest features per ticker. Training-serving skew can enter at this split.
- **Assumption (decided in Lab 4):** Free Edition has no online tables, so the serving path gets features one of three ways: the request carries them, the endpoint loads a daily snapshot of the latest features, or it queries Lakebase (managed PostgreSQL, one project on Free Edition).
- The dashed line is the secondary Minikube copy: it uses the same registry alias but is not on the critical path.

#### Deployment

```mermaid
flowchart TB
    subgraph GIT["GitHub repository"]
        SRC["src/ (plain Python), databricks.yml (Asset Bundle),<br/>serving/ (Dockerfile, K8s manifests), CI lint"]
    end
    subgraph DBX["Databricks Free Edition (serverless only)"]
        direction LR
        VOL["UC Volumes + Delta tables<br/>bronze / silver / gold"]
        JOBS["Lakeflow Jobs<br/>ingest, features, train, score, monitor"]
        MLF["Managed MLflow<br/>+ Unity Catalog registry"]
        SRV["Model Serving endpoint (CPU)"]
        VS["Vector Search + Foundation Model APIs<br/>(Lab 3)"]
    end
    subgraph LAP["Laptop: Minikube, secondary copy for learning (Lab 4)"]
        direction LR
        SVC["Model service pod<br/>FastAPI + LightGBM"]
        PG["Prometheus + Grafana"]
    end
    GIT -- "databricks bundle deploy" --> DBX
    GIT -- "docker build (tag = commit), kubectl apply" --> LAP
    SVC -- "load model by alias, HTTPS + token" --> MLF
```

### 6.2 Infra

The column "This project" lists what actually runs. The course reference stack and the cloud equivalents are kept for comparison.

| Component | This project | Course local reference | AWS | GCP | Azure |
| --- | --- | --- | --- | --- | --- |
| Object storage, data lake | Unity Catalog Volumes + Delta tables | MinIO (`pgsty/silo`) | Amazon S3 | Cloud Storage | Blob Storage |
| Data versioning | Delta Lake time travel (table version as the data version id) | DVC 3.67.1 + MinIO remote | S3 + DVC / Iceberg | GCS + DVC | Blob + DVC |
| Warehouse | Delta tables, serverless SQL warehouse (2X-Small) | PostgreSQL 16 | Amazon RDS / Redshift | BigQuery | Azure Database for PostgreSQL |
| Orchestrator | Lakeflow Jobs, defined in a Databricks Asset Bundle | Apache Airflow 3.3.1 | Amazon MWAA | Cloud Composer | Azure Data Factory |
| Experiment tracking and model registry | Managed MLflow + Unity Catalog model registry (aliases) | MLflow 3.16.1 (PostgreSQL + MinIO) | SageMaker with MLflow | Vertex AI Experiments and Model Registry | Azure ML with MLflow |
| Feature store | Feature Engineering in Unity Catalog (offline, point-in-time) | Feast 0.66.0 | SageMaker Feature Store | Vertex AI Feature Store | Azure ML managed feature store |
| Online serving | Databricks Model Serving endpoint (CPU). Secondary copy for learning: FastAPI in Docker on Minikube 1.33.1, model loaded from the UC registry | FastAPI on Minikube, with MLflow in the cluster | Amazon EKS | GKE | AKS |
| Model and data monitoring (Lab 4) | Evidently in a scheduled Databricks job, AI/BI dashboard, SQL alert by email | Evidently in a K8s CronJob | SageMaker Model Monitor | Vertex AI Model Monitoring | Azure ML model monitoring |
| Service metrics (Lab 4) | Serving endpoint metrics in Databricks. Prometheus + Grafana for the Minikube copy | Prometheus + Grafana | Amazon CloudWatch | Cloud Monitoring | Azure Monitor |
| Vector store (Lab 3) | Databricks Vector Search (1 endpoint on Free Edition) | pgvector 0.8.7 | OpenSearch Serverless | Vertex AI Vector Search | Azure AI Search |
| LLM inference (Lab 3) | Databricks Foundation Model APIs (pay-per-token, no local GPU needed) | vLLM 0.30.0 or an API | Amazon Bedrock | Vertex AI generative AI | Azure OpenAI |

Spark and Kafka are **not needed**. The data is daily and small (500 tickers × ~6,500 days ≈ 3 million price rows), so pandas on serverless compute is enough. The Delta tables are read with Spark only to load them into pandas.

**Free Edition limits that affect the design:**
- Serverless compute only, with no GPU. A daily fair-usage quota applies, and when it is exceeded, compute is shut down for the rest of the day.
- At most 5 concurrent job tasks.
- One Vector Search endpoint.
- No online tables.
- Outbound internet is limited to trusted domains. Yahoo and SEC were verified as reachable on 2026-11-16.
- No SLA, and accounts that stay inactive for a long time may be deleted.

Mitigation: everything is code in git, so `databricks bundle deploy` rebuilds the jobs in any workspace, including a reviewer's own Free Edition account. Screenshots of every required run are kept in `docs/img/`.

**Managed-versus-local trade-off:**
- Gained: no services to install, upgrade or connect, and lineage from table to model is built in.
- Lost: control over the internals, portability (partially kept by plain-Python `src/`), and hands-on Docker and Kubernetes experience. Lab 4 regains the last one with the secondary Minikube copy.

### 6.3 Performance

- **Online budget (Databricks Model Serving endpoint):** p95 < 500 ms per request, of which: feature lookup ≤ 50 ms (source decided in Lab 4, see 6.1), five quantile model predictions ≤ 20 ms, SHAP top-3 ≤ 200 ms (**Assumption**, to be measured in Lab 4; SHAP is the most expensive step), serialization and overhead the rest. Throughput: about 1 request/s (single consumer).
- **Batch budget:** scoring of 500 tickers in < 10 minutes, once per trading day.
- **Batch versus online:** **batch is the primary mode.** The horizon is 6 months, features change daily, and the consumer builds a watch-list rather than making split-second decisions, so a full-universe daily score written to `gold.predictions` is enough and cheaper. The online endpoint exists for ad-hoc lookups of one ticker, including its explanation, and as the target of the Lab 4 serving work.

### 6.4 Security

- **Secrets:** none are committed. The Databricks CLI authenticates with OAuth or a personal access token stored in `~/.databrickscfg`, which is outside the repository. Jobs read secrets from a Databricks secret scope. On Minikube (Lab 4), the token for the registry becomes a Kubernetes Secret. The SEC User-Agent contact string is configuration, not a secret.
- **Access:** the workspace belongs to the author. For the defense, a reviewer can be invited as a read-only user. Unity Catalog permissions control who reads the tables and the model, and the serving endpoint requires a Databricks token.

### 6.5 Data privacy

- **Personal data:** none about individuals. The dataset contains public market prices and public company filings. Filings name executives; they are not extracted as features and are not stored separately from the filings.
- **Retention:** raw data is kept for the project's lifetime because it is needed for reproducibility. Delta time travel only works while the old data files exist, so the bronze and gold tables set `delta.deletedFileRetentionDuration` and `delta.logRetentionDuration` to at least 365 days, and `VACUUM` never runs with a shorter window. No user-level data is stored: requests are logged by ticker and timestamp only.
- **Terms of use:** Yahoo Finance data is for personal / educational use only (**Assumption**: not redistributed; the repository contains no raw data).

### 6.6 Monitoring and alarms

First draft; Lab 4 makes it real.

| What is logged / computed | Threshold (all **Assumptions**) | Who is alerted |
| --- | --- | --- |
| Pipeline freshness: latest price date in `silver.prices` | Alert if older than 2 trading days (catches a job that "succeeds" but re-reads the same partition) | ML engineer (the author) by email (Databricks SQL alert) |
| Row counts per ingestion run and per ticker | Alert if a run's row count is 0 or below 80% of the previous run's | ML engineer |
| Quality gate failures (schema, nulls, ranges) | Any failure stops the run and alerts | ML engineer |
| Feature drift (Evidently, population stability / KS test) on each feature versus the training reference | Alert if more than 30% of features drift for 5 consecutive days | ML engineer |
| Prediction distribution and interval width (10–90 spread) | Alert if the median spread moves by more than 50% versus the last 90 days | ML engineer |
| Quantile crossing rate in raw model outputs | Alert above 5% of predictions | ML engineer |
| Quantile coverage on matured labels | Alert if any quantile's coverage deviates by more than 5 percentage points from nominal over the last 3 months of matured predictions | ML engineer, triggers the retraining review (5.5) |
| Latency p95, error rate, fallback rate (online: serving endpoint metrics; Prometheus for the Minikube copy) | p95 > 500 ms, errors > 1%, fallback > 0 | ML engineer |

Because labels arrive after 6 months, coverage cannot be checked for new predictions for 6 months; the label-free rows above are the only early warning in that window.

### 6.7 Cost

**Actual cost: 0 USD per month.** Everything runs on Databricks Free Edition, which is free for non-commercial use. The price is its limits (6.2), not money. The Minikube copy runs on the laptop.

**Paid estimate:** what the same system would cost on a paid Databricks workspace. **Assumption:** this is not measured yet. Lab 4 fills it in as follows: (DBUs consumed per job run and per hour of the serving endpoint, read from the job run details) × (the list price per DBU for serverless jobs and model serving) × (runs per month). The data costs nothing, because Yahoo and EDGAR are free.

For comparison, Lab 1 estimated about 500 USD per month for the self-hosted stack on AWS (MWAA alone about 300 USD). Most of that came from always-on services. Serverless compute is billed only while a job runs, and our jobs are short and run once a day, so the paid estimate is expected to be much lower.

### 6.8 Integration points

| Party | Role | Contract |
| --- | --- | --- |
| Yahoo Finance | Upstream owner of prices | Unofficial API, no SLA. Contract: daily OHLCV + adjusted close per ticker; the pipeline's quality gate rejects a batch with missing columns or non-positive prices. Fallback source: Stooq. |
| SEC EDGAR | Upstream owner of filings and XBRL facts | Official API, fair-use rate limit (about 10 requests/s) and a User-Agent with contact details. Schema is stable per XBRL tag; changes are caught by the quality gate. |
| Constituents list | Upstream universe and sector table | Static CSV in the repository, refreshed manually each quarter. |
| Portfolio analyst | Downstream consumer | HTTPS `POST` to the Databricks Model Serving endpoint (token required) and the Delta table `gold.predictions`. Response schema: ticker, as-of date, five quantiles, p_outperform, top-3 features, model version, data version, `fallback` flag. Changes to the schema are versioned (`/v1/`). |
| ML engineer (author) | Alert recipient | Email from a Databricks SQL alert with the alert name, the metric, its value and a link to the dashboard. |

### 6.9 Risks and uncertainties

| Risk | Mitigation |
| --- | --- |
| Survivorship bias: using today's S&P 500 constituents leaves out companies that were delisted or dropped | Documented as a known bias; the evaluation reports per-year results; if a point-in-time constituents list is found, it replaces the static one |
| Returns are close to unpredictable; the candidate may not beat the baseline | The baseline is a valid production model by design (5.3); the project is graded on the system, not on alpha |
| Yahoo's unofficial API changes or blocks requests | Raw data is versioned so past runs stay reproducible; Stooq as a fallback; the quality gate catches schema breaks |
| Training-serving skew from restated fundamentals | Store values as first filed, join by filing date (5.3) |
| Label delay of 6 months hides model degradation | Label-free monitoring (6.6); scheduled retrain every 3 months regardless |
| Overlapping 6-month label windows leak information between train and test | Purged boundaries (5.4) |
| Market regime change (for example 2022) invalidates the learned relationships | Per-year reporting and the "no worse in the most recent year" promotion rule |
| Free Edition fair-usage quota shuts compute down for the day (for example just before the defense) | Keep jobs small (a sample of tickers, small batches); avoid heavy runs before the defense; keep screenshots of every required run in `docs/img/` |
| Free Edition account deleted after inactivity, or limits change | Everything is code in git (Asset Bundle, `src/`); `databricks bundle deploy` rebuilds the jobs in a new workspace; raw data can be re-ingested from the sources |
| Outbound internet allowlist changes and Yahoo or SEC become unreachable from Databricks | Fallback: run the extract step locally or in GitHub Actions and upload the raw files to the UC Volume with the Databricks CLI; the rest of the pipeline is unchanged |
| Vendor lock-in to Databricks | Business logic stays plain Python in `src/`, independent of the platform; only orchestration and storage are Databricks-specific |

## 7 Other

### 7.1 Alternatives

| Alternative rejected | Pros | Cons | Reason |
| --- | --- | --- | --- |
| **1–5 year horizon model** (the original idea) | Closer to "long-term investing"; fundamentals matter more at long horizons | Labels arrive 1–5 years late, so there is nothing to monitor or retrain on within the course; a 5-year label needs 15 or more years of history to hold out a single period; far fewer independent samples | Label delay makes the system unobservable; the 6-month horizon gives 30+ non-overlapping holdout windows |
| **Binary classifier** (outperform / not) | Simple; easy to explain; one model | No magnitude, no uncertainty, calibration of spread cannot be checked | Quantile regression gives a distribution and a derived probability |
| **Full parametric distribution** (for example a normal or Student-t head from a neural network) | A full density | Assumes a distribution shape; returns are fat-tailed and skewed; heavier tooling | Five quantiles are distribution-free and cheap to monitor via coverage |
| **Kafka + Spark streaming** | Real-time ingestion | Adds complexity and cost with no benefit at daily frequency | Daily batch is enough (section 6.3) |
| **Paid data vendor** (for example Bloomberg, Refinitiv) | Point-in-time, survivorship-free data | Cost, licence, not reproducible by a reviewer | Free sources keep the repository reproducible |
| **Self-hosted course reference stack** (MinIO, DVC, PostgreSQL, Airflow, MLflow, Feast in Docker; Minikube for serving) | Full control; runs offline; teaches every component's internals; matches the lab text one to one | About 8 services for one person to install, connect, upgrade and debug; most of the time goes to infrastructure, not to the pipeline | Databricks provides the same layers as one platform; Docker and Kubernetes are still learned through the secondary Minikube copy (6.1) |
| **DVC for data versioning** | The course reference; Git-like workflow; storage-agnostic | A second versioning system next to Delta, with its own remote and credentials | Delta time travel versions every table write; the table version is the data version id |
| **Paid Databricks workspace** | No Free Edition limits (GPU, quotas, open internet, online tables) | Cost | Free Edition covers everything the labs need; revisit if a limit blocks a lab |

### 7.2 Experiment results

Placeholder; Lab 2 fills this in (baseline and candidate pinball loss, coverage per quantile, MLflow run links).

### 7.3 Monitoring results

Placeholder; Lab 4 fills this in (dashboard screenshots, an injected drift and the alert received).

### 7.4 Milestones

- **Lab 2:** a Databricks Asset Bundle with a Lakeflow Job (extract, validate, transform, load, build_features, quality_check) writing versioned bronze, silver and gold Delta tables; the rerun of a batch does not duplicate rows; a quality gate that fails on a broken batch; the baseline and LightGBM quantile models tracked in MLflow; a model registered in Unity Catalog with the alias `champion` and lineage tags (data version and commit); one command reproduces a registered run.
- **Lab 3:** an LLM component that retrieves from the 10-K / 10-Q corpus (Databricks Vector Search, Foundation Model APIs), with an evaluation set, versioned prompts and cost / latency recorded, to answer questions about the forecasted company.
- **Lab 4:** a Databricks Model Serving endpoint loaded by alias, scheduled Evidently reports with a dashboard and an email alert, and an injected drift reaching the on-call engineer. In addition, a secondary copy of the model service in Docker on Minikube with health probes and Prometheus/Grafana, and one command to bring everything up.
- **Lab 5:** an agent that calls the forecast service and the filing retriever as tools, with persisted traces and a ten-task evaluation run twice.

### 7.5 Changelog

| Date | Lab | Change and reason |
| --- | --- | --- |
| 2026-10-18 | Lab 1 | First draft. |
| 2026-11-16 | Lab 2 | Marked the document as living: it is revised as each lab clarifies the design. |
| 2026-11-16 | Lab 2 | Platform changed to Databricks Free Edition for the whole system; Docker + Minikube only as a secondary serving copy for learning. Updated 4, 5.3, 5.5, 6.1–6.9, 7.1, 7.4 to match. Reason: one person cannot operate the self-hosted stack; the lecturer confirmed that the pipeline matters, not the specific tools. |
