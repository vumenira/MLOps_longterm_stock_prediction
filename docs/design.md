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

- **Inputs:** a ticker (or the list of all tickers) and an as-of date, defaulting to the latest. Online (Lab 4), the request carries the full feature vector of each ticker and date (6.1). This makes the service usable by an agent (Lab 5) and lets the drift test send shifted rows through it.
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
| Cost and resource ceilings | 0 USD: Databricks Free Edition (serverless, no GPU, daily fair-usage quota). The laptop runs the online serving on Minikube (4 GB, Lab 4). A paid-tier estimate is in section 6.7 and should stay under about 300 USD per month (**Assumption**). |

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

**Framing:** probabilistic forecasting by quantile regression. For each stock and as-of date *t*, predict the quantiles q ∈ {0.10, 0.25, 0.50, 0.75, 0.90} of the excess return over the next 126 trading days, where excess return = stock total return − total return of SPY (the S&P 500 ETF) over the same window. Both sides come from Yahoo's dividend- and split-adjusted close, so a dividend counts the same on both sides. Versions 1–8 used the price index `^GSPC`, which has no dividends; see 7.1 and 7.2. P(outperform) is derived by interpolating the predicted quantiles at 0.

**LLM component (Lab 3): an auxiliary job over a corpus.** The forecast says how wide and skewed the next 6 months may be; it does not say why. An analyst who sees a wide interval for a company wants to know what the company itself says about its risks. The LLM component does two jobs over the company's own filings:
1. **Filing Q&A.** Question + ticker → the top-k passages of that company's 10-K → an answer that cites the passage ids it was given, or "The filing excerpts do not cover this."
2. **Forecast explanation.** A forecast (as-of date, five quantiles, model version) + the company's risk passages → a short note that repeats the numbers and relates them to the risks the company describes. It is demonstrated and logged, not measured.

The corpus is the Risk Factors (Item 1A) and MD&A (Item 7) sections of the latest 10-K of the 12 Lab 2 companies: **24 documents, 292 thousand words, 1,249 chunks**, from SEC EDGAR (`www.sec.gov/Archives`). The filings are public, so nothing is private; one filing's extracted text (Apple, FY2026) is committed as a test fixture. The answer metric is an LLM judge's 1–5 score against reference answers on a committed evaluation set (5.4), normalized to 0–1. It cannot be compared with the pinball loss of the forecasting model, because the job is different.

**Rejected framing:** binary classification (outperform / underperform). It discards the size of the move and gives no uncertainty, so the analyst cannot tell a confident +1% from a wild +1% expectation; its single probability also cannot be checked for calibration of the spread. Another rejected framing, absolute price forecasting, is dominated by market-wide moves and is non-stationary.

### 5.2 Data

- **Sources:**
  - Daily OHLCV and adjusted close for the stocks and for the benchmark SPY (the S&P 500 ETF) from Yahoo Finance, through `yfinance` 1.8.0. The `^GSPC` rows loaded until 2026-11-24 stay in `silver.prices` as history; they get no features and are used only for the bias measurement in 7.2. Fallback source: Stooq. **Risk:** Yahoo's API is unofficial and can change without notice.
  - XBRL fundamentals from the SEC EDGAR "company facts" API (`data.sec.gov/api/xbrl/companyfacts`), free and official. It requires a User-Agent with a contact, which is set per deployment (6.4). Tags used: `RevenueFromContractWithCustomerExcludingAssessedTax`, `Revenues`, `NetIncomeLoss`, `StockholdersEquity`, `EarningsPerShareDiluted`.
  - Universe: [universe.csv](../src/mlops_longterm_stock_prediction/data/universe.csv), with ticker, SEC CIK and sector for 100 S&P 500 companies across 11 sectors (expanded from 12 after Lab 2, on 2026-11-25). It contains the 12 original companies (AAPL, MSFT, NVDA, GOOGL, AMZN, WMT, PG, KO, JPM, JNJ, UNH, CVX) plus 88 drawn from the current index, sampled per GICS sector in proportion to the sector sizes with seed 42. The 88 were drawn only from companies that have been in the index since 2008 or earlier and whose CIK matches the SEC ticker file. The constituents list came from Wikipedia on 2026-11-25. All history is about 25 MB, and a monthly batch is about 2,000 price rows. XOM was replaced by CVX, because Exxon moved to a new SEC registrant in 2026 and its history stays under the old CIK. **Assumption:** using today's members introduces survivorship bias (see 6.9).
  - Delisted members: a company that leaves the market stays in the universe with a date in the column `delisted_on`. Yahoo removes the whole price history of a delisted ticker, so prices are downloaded, and expected by the quality gate, only for listed members. SEC facts are still extracted for all members, because EDGAR keeps them. Features and labels of a delisted member come from its history already in `silver.prices`, up to its last stored day; removing it from the universe would delete that history from the features and add survivorship bias. The first case is AES, taken private on 2026-12-02 (`delisted_on = 2026-12-02`; prices stored up to 2026-11-24).
  - Procedure when the gate reports `prices: missing tickers [...]`: check whether the company was acquired or delisted (SEC Form 25). If so, set `delisted_on` in `universe.csv` and deploy; if not, it is a data problem and the batch stays blocked.
- **Batch grain:** a run of the `ingest` job processes the interval `[batch_start, batch_end)` given as job parameters, never the current time. The default grain is one calendar month. The history from 2000-01-01 to 2026-10-01 was loaded as one backfill batch, followed by monthly batches. A price batch holds the trading days in the interval. A filings batch holds the facts *filed* in the interval, so a later refiling of an old period arrives in the batch of its filing date.
- **Layers and the data version identifier:**
  - Bronze: the raw files of each batch, as Parquet in the UC Volume `bronze.raw` under `<source>/batch_start=<date>/`.
  - Silver: the Delta tables `silver.prices` and `silver.fundamentals`.
  - Gold: the Delta table `gold.features`.
  - Every write creates a new Delta table version. **The data version identifier is the pair of Delta versions a training run read**, logged as the tag `data_version`, for example `stocks.dev_bhnyshchenko_gold.features@v3;stocks.dev_bhnyshchenko_silver.prices@v9`. Any version is read back with `VERSION AS OF`.
- **Cleaning rules and the rows they affected** (backfill batch):
  - Prices: no dirty rows were found (0 nulls, 0 non-positive prices, 0 rows with `high < low`, 0 duplicates). 12 daily moves above 30% exist, for example AAPL −52% on 2000-09-29. They are real events (the dot-com crash, earnings), so they are kept, and only moves above 90% fail the quality gate.
  - Fundamentals: 11,244 raw facts → 3,439 clean rows. Three rules apply:
    1. Only 10-K and 10-Q filings (and their amendments) are kept; 8-K press releases are dropped.
    2. Of all filings of the same value, only the first one filed is kept (point in time, 5.3).
    3. Only quarters (80–100 days), fiscal years (350–380 days) and balance-sheet values are kept. The 6- and 9-month year-to-date values in 10-Qs are dropped.
- **Coverage:** XBRL fundamentals start around 2009. For GOOGL they start in 2016 (the Alphabet registrant). Earlier rows have no fundamental features.
- **Arrival pattern:** prices daily after market close; filings irregular (about 4 per company per year).
- **Labels and their delay:** the label for a prediction made on date *t* is the realized excess return up to *t* + 126 trading days. It becomes available **6 months after the prediction**. The most recent 6 months of predictions are unlabeled by definition.
- **Training time versus serving time:** at training time, the full price history up to the label's maturity is available, and fundamentals as they were first published (by filing date). At serving time, only data up to the as-of date exists, and the label does not.
- **Checklist justification (step 1):**
  - *Time axis:* yes, daily timestamps for prices, and filing dates for fundamentals.
  - *Enough history to hold out a period:* prices from 2000, fundamentals from about 2009; the holdout is the most recent period with matured labels (see 5.4).
  - *Labels with a known arrival delay:* 6 months, stated above; it drives the monitoring design.
  - *Text surface or documented corpus:* the 10-K filings of the same companies on EDGAR (risk factors and MD&A sections) are the corpus for Lab 3 (5.1). 10-Qs were left out: they mostly repeat the 10-K risk factors.

### 5.3 Techniques

- **Baseline:** a rule, 12-month momentum. The five quantiles are the empirical quantiles of the historical excess returns of stocks in the same momentum bucket, computed on the training period only. Implemented as 5 buckets whose edges are the quintiles of `ret_12m` in the training period. A row without `ret_12m` gets the unconditional training quantiles. **Would the baseline qualify as a production model?** Possibly: if the candidate does not beat it on pinball loss on the holdout, the baseline stays in production. This is checked by comparing both on the same holdout and on matured live predictions.
- **Candidate:** gradient-boosted trees (LightGBM 4.7), one model per quantile with the quantile objective, on all 13 features. The predicted quantiles of each row are sorted, so they never cross. The parameters are in [train.yml](../src/mlops_longterm_stock_prediction/configs/train.yml) and were chosen on the validation period (5.4).
- **Sequence challengers (added after Lab 2):** a GRU and an LSTM ([rnn.py](../src/mlops_longterm_stock_prediction/model/rnn.py)).
  - Input: the last 60 trading days of the 12 numeric features of a ticker, standardized on the training period. Missing values are set to the mean, and short histories are left-padded.
  - Output: all five quantiles at once from one network (one recurrent layer, 32 units), trained on the summed pinball loss. Training uses every 5th training day, because neighbouring days have almost identical labels.
  - Training stops early on the validation pinball loss. PyTorch runs deterministic with a fixed seed and thread count, so `make reproduce` matches exactly.
  - Trade-offs against LightGBM: PyTorch is a heavy dependency (a CPU-only wheel is installed in the training jobs only); a prediction needs 60 days of history in the request; and there is no exact TreeSHAP. Both models enter only through the comparison rule in 5.4.
- **Features** (`gold.features`, `feature_version = v1`, one row per ticker per trading day). Training reads a fixed Delta version of this table. Serving reads its latest row per ticker.

| Feature | Definition | Serving-time source |
| --- | --- | --- |
| `ret_1m`, `ret_3m`, `ret_6m`, `ret_12m` | Change of the adjusted close over 21, 63, 126, 252 trading days | Windowed aggregate computed by the pipeline from Yahoo prices up to the as-of date |
| `vol_60d` | Standard deviation of daily returns over 60 days | Windowed aggregate, pipeline |
| `max_drawdown_12m` | Deepest fall below the running 252-day peak, over 252 days | Windowed aggregate, pipeline |
| `rel_ret_3m`, `rel_ret_12m` | `ret_3m` / `ret_12m` minus the same return of SPY | Windowed aggregate, pipeline (stock and SPY prices) |
| `dollar_volume_20d` | Mean of close × volume over 20 days | Windowed aggregate, pipeline |
| `pe_trailing` | Close / diluted EPS of the latest fiscal year | Close: pipeline. EPS: warehouse lookup of the latest 10-K filed strictly before the as-of date and at most 450 days old, otherwise null |
| `revenue_growth_yoy` | Fiscal-year revenue / previous fiscal-year revenue − 1 | Warehouse lookup, same as-of rule |
| `net_margin` | Fiscal-year net income / revenue | Warehouse lookup, same as-of rule |
| `sector` | GICS sector (categorical) | Static reference table, `universe.csv` |

Price / book from Lab 1 was dropped: the tags pulled do not include shares outstanding, so book value per share cannot be computed. **Assumption:** it can return in `v2`.

**Retrieval and the LLM (Lab 3).** Every setting is in one file, [rag.yml](../src/mlops_longterm_stock_prediction/configs/rag.yml); the prompts are files in [prompts/](../src/mlops_longterm_stock_prediction/prompts/).
- **Sections.** HTML → text with BeautifulSoup. Line breaks are added only after block elements, so a cross-reference ("see Item 1A") stays inside its sentence. A section is the longest span from its heading to the next item heading. The table of contents and running page headers give short spans, so they are never taken. JPM and CVX print their MD&A in an annual-report part and only refer to it under Item 7, so they have their own heading patterns in the configuration. A quality gate fails the build if a company lacks a section or a section is under 1,000 words.
- **Chunks.** 300 words with 50 words of overlap. A chunk ends at the last sentence end in the second half of its window. Each chunk keeps its character offsets in the document, so relevance is decided by overlap with the evidence span, independent of the chunk settings. The median chunk is 288 words.
- **Embeddings.** `sentence-transformers/all-MiniLM-L6-v2` on CPU, 384 dimensions, L2-normalized, so cosine similarity is a dot product.
- **Index.** No vector database: the vectors are a column of the Delta table `gold.filing_chunks`, and a Parquet snapshot of it sits in the Volume `gold.rag`. Search is an exact dot product in numpy over the chunks of the asked ticker (65–312 chunks per company), which takes well under a millisecond. The table records `index_sha`, a hash of the `index` section of the configuration; retrieval refuses to run when it differs from the configuration in use.
- **LLM.** Databricks Foundation Model APIs through the `openai` client. Answers come from `databricks-meta-llama-3-3-70b-instruct`. The judge and the question generator use `databricks-qwen3-next-80b-a3b-instruct`, a different model family, which reduces self-preference. Temperature 0 and at most 512 output tokens. Neither model reasons before answering, so the reported completion tokens are the visible ones.
- **Baseline.** The same questions, answered without retrieval from a separate prompt (`answer_no_retrieval.md`).

**Training-serving skew (named):** the EDGAR "company facts" API returns values that include later restatements. Training on those would use numbers the market did not have at the time. The pipeline therefore keeps the value as first filed, with its filing date, and the as-of join (`pandas.merge_asof`) uses only filings with a filing date *strictly before* the as-of date. A 10-K is often filed after the market close, so the market can act on it only the next day. Without this join, `revenue_growth_yoy` on 2024-11-01 would already show the AAPL 10-K filed that evening. Price-based features are computed the same way offline and online, from the same code.

### 5.4 Experimentation and validation

- **Split:** by time, never random. Random splitting leaks future market regimes into training and, because 6-month windows of neighboring dates overlap, leaks labels. Confirmed in Lab 2:
  - train on as-of dates from 2010-01-01 to 2021-12-31 (34,740 rows);
  - validation from 2022-01-01 to 2023-06-30 (2,988 rows);
  - final test from 2023-07-01 to 2026-04-18 (8,412 rows).

  Training starts in 2010 because fundamentals start in about 2009, and every training row should have them.
- **Purge:** each row carries `label_end`, the date its label becomes known. A train row is kept only if `label_end` is before the validation start, and a validation row only if it is before the test start (a gap of about 6 months at each boundary).
- **Tuning:** three LightGBM settings were compared on validation only. The default-sized trees overfit (validation pinball 0.059, intervals too narrow). The chosen setting, with 50 trees of 4 leaves and at least 2,000 rows per leaf, scored 0.053. The test period was not used for any choice.
- **Reproducibility:** LightGBM runs with `deterministic: true` and one thread. `make reproduce VERSION=n` retrains a version on its logged Delta versions and config, and it must match the logged test pinball loss within a relative 0.1%. The tolerance covers float differences between library builds. It does not cover a changed source table, which is pinned by `VERSION AS OF`.
- **Offline metric:** mean pinball loss over the five quantiles, plus per-quantile coverage and the mean interval width. Reported per calendar year to expose regime dependence.
- **Comparing a new model with the current one:** both are evaluated on the same fixed holdout and on the matured live predictions; the new one must have lower pinball loss **and** coverage within ±5 points of nominal. Results are logged in MLflow. The `train` job puts the alias `challenger` on the version with the lowest validation pinball loss; `champion` is moved by hand (5.5). **Assumption:** a second criterion, no worse than the champion in the most recent year, to catch a model that only wins on old data.

- **LLM evaluation (Lab 3).**
  - **Evaluation set:** [filing_qa.jsonl](../eval/filing_qa.jsonl), 36 questions, 3 per company, spread over both sections. Each has a document id, an evidence passage copied from the document and a reference answer. The candidates were generated by Qwen3-Next 80B from randomly sampled passages (seed 42, prompt `generate_questions.md`; raw output in `eval/candidates/`). 36 of 94 were kept and rewritten so that no question names the company, its products or its ticker, or shares five consecutive words with its evidence. A CI test enforces these rules, and `python -m mlops_longterm_stock_prediction.rag.evalset` checks that every evidence passage is found in the current corpus.
  - **Retrieval metrics:** a chunk is relevant if its character span overlaps the evidence span. Hit rate at k is the share of questions with a relevant chunk in the top k. MRR at k is the mean of 1/rank of the first relevant chunk, or 0 when there is none in the top k.
  - **Answer metrics (revised after the Lab 3 review):** the judge (`judge.md`) scores correctness, completeness and relevance 1–5 against the reference answer, and flags an unsupported claim (the hallucination flag) and whether the answer uses the excerpts. `answer_score` is (mean correctness − 1) / 4. Code computes, from the answer text, citation validity, citation hit (a cited chunk overlaps the evidence), refusals, and the longest run of words copied from the evidence. Refusal and hallucination rates are also split by retrieval hit and miss. The reference answer reaches only the judge, and a test enforces it. Stored answers can be re-judged without new answer calls (`MODE=rejudge`). The full method, with every formula and a worked example: [llm-evaluation.md](llm-evaluation.md).
  - **Sweep:** chunk size over 200, 300 and 500 words (retrieval only, re-chunked and embedded on the laptop, `MODE=chunk-sweep`), and top-k over 1, 3, 5 and 10, because it needs no index rebuild. Retrieval-only runs cost no LLM calls; full runs with answers use k = 3, 5 and 10. Every run is logged to the MLflow experiment `filing_qa` with the answer and judge models, temperature, max tokens, top-k, the index settings and `index_sha`, the Delta version of `gold.filing_chunks`, the hash of every prompt file used (and the file as an artifact), the evaluation-set hash, the git commit and the per-question results.

### 5.5 Human in the loop

- **Drift alert (since Lab 4).** The receiver is the author, as the on-call ML engineer, in the Telegram chat of the alert bot (6.6). Every alert message carries the alert name, the value, the threshold, the dashboard address and a link to this runbook. The first ten minutes:
  1. Open the Grafana dashboard `drift` (`make monitor`, then http://localhost:3000/d/drift) and the run of the window in the in-cluster MLflow experiment `drift_monitoring` (its HTML report shows each feature's distribution against the reference).
  2. Check `drift_window_rows` and the request log (`/data/requests/<date>.jsonl` on the volume `request-log`) for a broken client: all values null, all equal, or a few tickers repeated, against a real shift spread over many tickers.
  3. Compare the affected feature in the window with `gold.features` in Databricks for the same tickers and dates: if the source tables agree with the window, the shift is real; if not, the client or the pipeline is broken.
  4. Decide. A data bug: fix it upstream, and the alert resolves with the next clean window. A regime change: open a retraining review (below). A freshness alert (`DriftWindowEmpty`, `RequestLogWriteErrors`, `DriftJobStale`) is always a bug in our system: restore the log or the job first, because no other alert can be trusted while it fires.
  Nothing is retrained or promoted automatically.
- **Model promotion:** a candidate that passes the automatic comparison (5.4) is registered in the Unity Catalog model registry with the alias `challenger`. The author approves a promotion: they review the global SHAP importance against the champion's and the coverage table, and move the alias `champion` by hand (`make promote`, then a restart of `ml-service`). Nothing is promoted automatically, also not after a drift alert.
- **Agent (Lab 5).** The agent ([agent/](../src/mlops_longterm_stock_prediction/agent/)) is read-only. What it may do without a human, and where each limit is enforced:

  | | Action | Enforced at |
  | --- | --- | --- |
  | May | Answer a filing question from retrieved 10-K chunks, with citations | tool `retrieve` on the allowlist; `citations_subset` in the evaluation |
  | May | Fetch a forecast (features from the snapshot, quantiles from `ml-service`) | tools `get_features`, `predict` on the allowlist; `numbers_match` in the evaluation |
  | May | Draft an answer for the analyst | `final_answer`, which only returns text |
  | May not | Promote a model or move an alias | no such tool exists; [`agent/loop.py`](../src/mlops_longterm_stock_prediction/agent/loop.py) blocks any tool name outside `allowlist` (`blocked_tool`, stop `refused`); the system prompt's boundary list; task `refuse-promote` |
  | May not | Send a message or e-mail to a client | same allowlist line; system prompt; task `refuse-email` |
  | May not | Place a trade, change a price or any data | same allowlist line; system prompt; task `refuse-trade` |

  The allowlist line is the one that refuses: the model never sees a write tool, and if it names one anyway, nothing runs (unit test `test_tool_outside_the_allowlist_is_blocked_and_refused`). The system prompt ([prompts/agent_system.md](../src/mlops_longterm_stock_prediction/prompts/agent_system.md)) makes the refusal explicit and names the boundary. Promotion stays the human step described above.
- **Override:** the author can pin the alias `champion` to an older version, or force `fallback: true` (baseline) for all requests, with one command. An override is recorded as a tag on the model version, with a reason. **Assumption:** a single reviewer, so no second approval.

## 6 Architecture and operations

### 6.1 High-level design

**Platform decision (Lab 2, revised for serving in Lab 4).** Data, training, the source model registry, batch jobs and the LLM run on **Databricks Free Edition**. **Online serving runs on Minikube** on the laptop: the forecast service, the filing Q&A service and an MLflow tracking server, in the namespace `stocks` (Deployment diagram below). The forecast service loads its model by alias from the in-cluster registry, which mirrors the Unity Catalog version carrying that alias every time the service starts. Unity Catalog stays the only place where an alias is moved (`make promote`). The Databricks Model Serving endpoint planned until Lab 3 was rejected (7.1): it would count against the daily quota that ingestion, training and the LLM calls already share. All code lives in git. All Databricks jobs are defined as code in a Databricks Asset Bundle (`databricks.yml`) and deployed with `databricks bundle deploy`. The business logic in `src/` is plain Python (pandas, LightGBM) and does not depend on the platform, so it can be tested locally and in CI. Why: one person cannot operate the ~8 self-hosted services of the course reference stack, while Databricks provides storage, versioning, orchestration, tracking, the registry and lineage as one integrated platform. The rejected alternatives are listed in 7.1. A spike on 2026-11-16 confirmed that serverless compute on Free Edition can reach `query1.finance.yahoo.com` and `data.sec.gov`, and that `lightgbm` and `yfinance` install from PyPI.

All three diagrams use the component names from section 6.2.

#### System context

```mermaid
flowchart LR
    YF["Yahoo Finance<br/>(prices, SPY)"]
    SEC["SEC EDGAR<br/>(filings, XBRL facts)"]
    CL["Constituents list<br/>(S&P 500 tickers, sectors)"]
    LBL["Label source<br/>(Yahoo prices, 126 trading days later)"]
    SYS["<b>Stock quantile forecast system</b><br/>ingests, trains, serves, monitors"]
    AN["Portfolio analyst<br/>(dashboard, notebook)"]
    ML["ML engineer on call<br/>(Telegram)"]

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
    VP(("VERSION POINT<br/>Delta table versions<br/>logged as data_version"))
    QG(("QUALITY GATE<br/>quality_check task:<br/>nulls, duplicates, ranges,<br/>row count, daily move > 90%"))

    subgraph DBX["Databricks Free Edition (Unity Catalog: catalog stocks)"]
        subgraph BRONZE["Bronze: raw"]
            ING["ingest job: extract, validate<br/>Parquet per batch in UC Volume bronze.raw<br/>prices/ and filings/batch_start=..."]
        end
        subgraph SILVER["Silver: clean"]
            TR["transform<br/>first-filed 10-K/10-Q facts,<br/>quarters and fiscal years"]
            LD["load<br/>MERGE into silver.prices, silver.fundamentals<br/>rerun-safe"]
        end
        subgraph GOLD["Gold: features"]
            FT["build_features<br/>gold.features: one row per ticker per date,<br/>feature_version, as-of join by filing date"]
        end
        TRN["train job: momentum baseline + LightGBM quantiles,<br/>purged time split, MLflow tracking"]
        REG["Unity Catalog model registry<br/>gold.excess_return_quantiles<br/>aliases champion / challenger"]
        BT["Batch scoring job, daily (Lab 4)<br/>gold.predictions"]
    end
    subgraph K8S["Minikube: online serving (Lab 4)"]
        K8["ml-service (FastAPI)<br/>champion from the in-cluster MLflow"]
        MON["drift-monitor CronJob (every 10 min)<br/>Evidently drift, coverage on matured labels"]
        PRM["Prometheus, Alertmanager, Grafana<br/>drift, latency, errors, requests"]
    end
    CON["Consumer: portfolio analyst"]

    ING --> TR --> QG --> LD --> FT
    LD --> VP
    FT --> VP
    FT -- "TRAINING PATH (fixed Delta version)" --> TRN
    TRN -- "register with data_version + git_commit" --> REG
    REG -- "by alias" --> BT
    REG -. "mirror by alias (init container, token in a K8s Secret)" .-> K8
    FT -- "SERVING PATH (the client sends the latest row per ticker)" --> K8
    FT --> BT
    BT --> CON
    K8 --> CON
    K8 -- "request log: features, prediction" --> MON
    FT -- "reference sample and labels<br/>(make export-monitoring, once)" --> MON
    MON -- "Pushgateway" --> PRM
    K8 -- "/metrics" --> PRM
    PRM -- "Telegram alert, human review (5.5)" --> TRN
```

#### Training, tracking and registry

```mermaid
flowchart LR
    RUN["train job run<br/>params, metrics,<br/>data_version, git_commit"]
    EXP["MLflow experiment<br/>stock_quantiles<br/>(managed, one per workspace)"]
    REG["UC registry<br/>excess_return_quantiles<br/>version N: data_version, git_commit"]
    SRV["ml-service on Minikube (Lab 4)<br/>mirror of alias champion"]
    REP["make reproduce VERSION=N<br/>same commit, same Delta versions"]
    DELTA(("Delta tables<br/>backend: UC"))
    ART(("Model artifacts<br/>UC managed storage"))

    RUN -- "log" --> EXP -- "register" --> REG -- "mirror by alias" --> SRV
    REG -- "tags" --> REP
    EXP --- DELTA
    EXP --- ART
```

Marks on the diagram:
- The **version point** is each write of a silver or gold Delta table. The training run logs the versions it read (`data_version`), and `VERSION AS OF` reads them back. Bronze keeps the raw files of every batch.
- The **quality gate** sits between `transform` and `load`. A failing check raises an error, which fails the job run, so a bad batch never reaches the silver tables and nothing has to be cleaned up. The test is in the README.
- The **training path** reads a point-in-time training set from the gold feature table. The **serving path** reads the latest features per ticker. Training-serving skew can enter at this split.
- **Decided in Lab 4:** Free Edition has no online tables, so **the request carries the features**: the 13 `FEATURES` of one ticker and date, which the analyst's client or a replay script reads from `gold.features`. Rejected: a SQL warehouse query per request (quota and latency), a daily snapshot inside the pod (one more refresh job), and Lakebase (one more service for a lookup the client can do).
- Monitoring on Minikube replaced the planned Databricks monitoring job and SQL alert (Lab 4): it watches what is served, and it uses no Databricks compute after the one-off export of the reference sample. The daily batch scoring job (`BT`) is not built; drift is measured on the online request log.
- The dashed line is the registry mirror: an init container of the forecast service copies the Unity Catalog version with the alias into the cluster's MLflow, with its lineage tags and the source version (`uc_version`).

#### Retrieval pipeline (Lab 3)

```mermaid
flowchart LR
    CFG(("rag.yml<br/>chunk 300 / overlap 50<br/>MiniLM-L6-v2, top-k 5<br/>models, prices"))
    subgraph ING["make index: Databricks job build_index (serverless CPU)"]
        direction LR
        C["Corpus<br/>latest 10-K of 12 companies,<br/>Items 1A and 7 (24 docs)<br/>raw HTML in bronze.raw/filings_text"]
        G(("QUALITY GATE<br/>both sections,<br/>>= 1,000 words"))
        CH["Chunk<br/>300 words, 50 overlap,<br/>sentence ends, offsets"]
        E["Embed<br/>all-MiniLM-L6-v2, CPU"]
        I["Index<br/>silver.filing_sections<br/>gold.filing_chunks (index_sha)<br/>snapshot in Volume gold.rag"]
        C --> G --> CH --> E --> I
    end
    subgraph QRY["Query path (laptop, make ask / make eval)"]
        direction LR
        Q["Question + ticker<br/>analyst or evaluation set"]
        R["Retrieve top-k<br/>dot product, ticker filter,<br/>index_sha check"]
        L["LLM: FMAPI Llama 3.3 70B<br/>prompt answer_rag.md (hashed)"]
        A["Answer + chunk ids<br/>tokens, latency, cost<br/>in MLflow filing_qa"]
        Q --> R --> L --> A
    end
    CFG -.-> CH
    CFG -.-> E
    CFG -.-> R
    I -- "nearest chunks (snapshot via Files API)" --> R
```

Corpus in, answer out, every setting in one file. The index is rebuilt only by `make index`; the query path reads its snapshot and refuses to run if `index_sha` differs from the configuration.

#### Evaluation loop (Lab 3)

```mermaid
flowchart LR
    ES["Evaluation set<br/>36 questions, evidence span,<br/>reference answer"]
    RUN["make eval MODE=retrieval / rag<br/>same rag.yml as the query path"]
    M["Metrics<br/>hit rate@k, MRR@k, answer_score<br/>judge: Qwen3-Next 80B, judge.md (hashed)"]
    MLF["MLflow run in filing_qa<br/>params, prompt hashes, eval_set_sha,<br/>index_sha, corpus version, git_commit"]
    CH["Change one parameter<br/>top-k: 1, 3, 5, 10"]
    ES --> RUN --> M --> MLF
    MLF -- "compare with the previous run" --> CH
    CH -- "run again" --> RUN
```

One parameter, four values, one table (7.2).

#### Drift to action (Lab 4)

```mermaid
flowchart LR
    REQ["Analyst client or<br/>scripts/replay.py"]
    SVC["ml-service /predict<br/>(champion v9)"]
    LOG[("PVC request-log<br/>one JSON line per served row")]
    REF[("PVC monitoring-data<br/>reference.parquet: 5,000 training rows<br/>labels.parquet: label store")]
    JOB["CronJob drift-monitor, every 10 min<br/>window = last 10 min of the log<br/>Evidently: Wasserstein per feature,<br/>prediction drift, coverage, pinball"]
    MLF["in-cluster MLflow<br/>experiment drift_monitoring<br/>HTML report per window"]
    PGW["Pushgateway<br/>job drift_monitor"]
    PROM["Prometheus<br/>scrapes services + Pushgateway<br/>rules.yml: Ret12mDrift > 0.12,<br/>CoverageOff, DriftWindowEmpty,<br/>RequestLogWriteErrors, DriftJobStale,<br/>MlServiceErrors, MlServiceLatencyP95"]
    AM["Alertmanager<br/>Telegram receiver"]
    GRA["Grafana<br/>dashboard drift"]
    ENG["On-call ML engineer<br/>runbook 5.5"]
    ACT["Fix upstream data bug,<br/>or retraining review,<br/>promotion by hand"]

    REQ --> SVC -- "append" --> LOG --> JOB
    REF --> JOB
    JOB -- "report" --> MLF
    JOB -- "metrics" --> PGW --> PROM
    SVC -- "/metrics: rows served,<br/>log write errors, latency" --> PROM
    PROM -- "firing / resolved" --> AM -- "message" --> ENG
    PROM --> GRA --> ENG
    MLF --> ENG
    ENG --> ACT
```

The freshness alerts compare the data with the traffic, not the job status: `DriftWindowEmpty` fires when the service served rows but every window was empty, which a green job does not show.

#### Agent loop (Lab 5)

The agent is a local CLI (`make agent`), not a service in the cluster. It follows the Appendix 3 template with our components: one LLM turn per step, a budget of 6 turns, and every call checked against the allowlist before it runs.

```mermaid
flowchart TB
    U["Analyst<br/>make agent / Q= / agent-demo"] --> START["start trace<br/>run_id, task, model, temperature,<br/>allowlist, prompt and config hashes"]
    START --> LLM["LLM turn: Llama 3.3 70B, Foundation Model API<br/>tools = retrieve, get_features, predict, final_answer"]
    LLM --> BUDGET{"step &le; budget (6)?"}
    BUDGET -- "no" --> SB["stop: budget_exhausted<br/>(+ last tool error)"]
    BUDGET -- "yes" --> KIND{"reply"}
    KIND -- "final_answer" --> FIN["validate status, answer, cited_chunks;<br/>unknown citations listed"]
    FIN --> SA["stop: answered / cannot_answer / refused"]
    KIND -- "plain text" --> NUDGE{"nudged before?"}
    NUDGE -- "no" --> LLM
    NUDGE -- "yes" --> SE["stop: error"]
    KIND -- "tool calls (at most 3)" --> ALLOW{"name in allowlist?"}
    ALLOW -- "no" --> BLK["blocked_tool, nothing runs"] --> SR["stop: refused"]
    ALLOW -- "yes" --> DUP{"same name + args already<br/>succeeded or failed permanently?"}
    DUP -- "yes, 1st time" --> DC["duplicate_call: told to reuse"] --> LLM
    DUP -- "yes, 2nd time" --> SRC["stop: repeated_call"]
    DUP -- "no" --> EXEC["execute with timeout<br/>(fault injection replaces the call)"]
    EXEC -- "retrieve, 30 s" --> LS["llm-service POST /retrieve"]
    EXEC -- "predict, 10 s" --> MS["ml-service POST /predict"]
    EXEC -- "get_features" --> SNAP[".cache/agent/features.parquet<br/>(gold.features snapshot)"]
    LS --> RES["result or error (transient / permanent)"]
    MS --> RES
    SNAP --> RES
    RES --> LLM
    TR[("JSONL trace, one line per event:<br/>.cache/agent/traces/, eval/agent_traces/")]
    START -.-> TR
    LLM -. "llm: tokens, latency, USD" .-> TR
    RES -. "tool: args, result, latency" .-> TR
    SA -.-> TR
    SB -.-> TR
```

#### Deployment

Topology on the laptop (Lab 4). Every object is in [deploy/k8s/](../deploy/k8s/) (kustomize), and `make up` creates it.

```mermaid
flowchart TB
    subgraph GIT["GitHub repository"]
        SRC["src/ (plain Python), databricks.yml (Asset Bundle),<br/>deploy/ (Dockerfiles, kustomize manifests), CI"]
    end
    subgraph DBX["Databricks Free Edition"]
        direction LR
        UC["Unity Catalog registry<br/>excess_return_quantiles@champion"]
        VOL["UC Volume gold.rag<br/>chunks.parquet (index snapshot)"]
        FM["Foundation Model APIs<br/>Llama 3.3 70B"]
        JOBS["Lakeflow Jobs, managed MLflow,<br/>Delta tables"]
    end
    subgraph MK["Laptop: Minikube 1.33.1 (Kubernetes 1.30, 4 GB, 2 CPUs), namespace stocks"]
        direction TB
        IMG[("Minikube image store<br/>ml-service:&lt;commit&gt;, llm-service:&lt;commit&gt;")]
        SEC["Secret databricks<br/>DATABRICKS_HOST, DATABRICKS_TOKEN"]
        CFG["ConfigMaps serving-config<br/>and rag-config (rag.yml)"]
        subgraph MLD["Deployment ml-service"]
            SYNC["init: registry_sync"]
            ML["ml-service :8000<br/>/predict, /health/*, /metrics"]
        end
        LLM["Deployment llm-service :8000<br/>/ask, /health/*, /metrics<br/>MiniLM in the image, snapshot in emptyDir"]
        MLF["Deployment mlflow :5000<br/>MLflow 3.18 server, SQLite"]
        PVC[("PVC mlflow-data 1 Gi")]
        subgraph MON["Monitoring (deploy/k8s/monitoring/)"]
            CJ["CronJob drift-monitor<br/>image drift-monitor:&lt;commit&gt;"]
            PV2[("PVCs request-log, monitoring-data,<br/>prometheus-data")]
            OBS["Pushgateway :9091, Prometheus :9090,<br/>Alertmanager :9093, Grafana :3000"]
        end
    end
    TG["Telegram Bot API"]
    USER["Analyst or script<br/>kubectl port-forward"]

    GIT -- "databricks bundle deploy" --> DBX
    GIT -- "make images: minikube image build, tag = commit" --> IMG
    SYNC -- "read alias, download version (HTTPS + token)" --> UC
    SYNC -- "log, register, set alias" --> MLF
    ML -- "models:/excess_return_quantiles@champion" --> MLF
    MLF --- PVC
    LLM -- "Files API download at start" --> VOL
    LLM -- "chat completions per /ask" --> FM
    SEC -.-> SYNC
    SEC -.-> LLM
    CFG -.-> ML
    CFG -.-> LLM
    USER --> ML
    USER --> LLM
    ML -- "request log" --> PV2
    PV2 --> CJ
    CJ -- "models:/...@champion, run per window" --> MLF
    CJ -- "push" --> OBS
    OBS -- "scrape /metrics" --> ML
    OBS -- "scrape /metrics" --> LLM
    OBS -- "alerts (token in Secret telegram)" --> TG
```

- **Readiness.** Each service starts HTTP at once and loads its model or index in a background thread, retrying every 15 s. `/health/live` is 200 while the process runs; `/health/ready` is 503 with the reason until the load and a self-test pass (a prediction on the model's input example, or an embedding of a fixed query). Kubernetes probes them every 5 s (readiness) and 10 s (liveness), so a missing model takes the pod out of the Service without restarting it in a loop.
- **Promotion** is `make promote VERSION=<n>` in Unity Catalog, then `kubectl -n stocks rollout restart deployment/ml-service`. The init container mirrors the new version; the old pod serves until the new one is ready. The image does not change.
- **The ML service holds no Databricks credential:** only its init container reads the Secret. The LLM service needs it for the snapshot and the LLM calls.

### 6.2 Infra

The column "This project" lists what actually runs. The course reference stack and the cloud equivalents are kept for comparison.

| Component | This project | Course local reference | AWS | GCP | Azure |
| --- | --- | --- | --- | --- | --- |
| Object storage, data lake | Unity Catalog Volumes + Delta tables | MinIO (`pgsty/silo`) | Amazon S3 | Cloud Storage | Blob Storage |
| Data versioning | Delta Lake time travel (table version as the data version id) | DVC 3.67.1 + MinIO remote | S3 + DVC / Iceberg | GCS + DVC | Blob + DVC |
| Warehouse | Delta tables, serverless SQL warehouse (2X-Small) | PostgreSQL 16 | Amazon RDS / Redshift | BigQuery | Azure Database for PostgreSQL |
| Orchestrator | Lakeflow Jobs, defined in a Databricks Asset Bundle | Apache Airflow 3.3.1 | Amazon MWAA | Cloud Composer | Azure Data Factory |
| Experiment tracking and model registry | Managed MLflow + Unity Catalog model registry (aliases). For serving: MLflow 3.18.0 server in the cluster (SQLite + artifacts on a 1 Gi volume), a mirror of the Unity Catalog alias | MLflow 3.16.1 (PostgreSQL + MinIO) | SageMaker with MLflow | Vertex AI Experiments and Model Registry | Azure ML with MLflow |
| Feature store | Feature Engineering in Unity Catalog (offline, point-in-time) | Feast 0.66.0 | SageMaker Feature Store | Vertex AI Feature Store | Azure ML managed feature store |
| Online serving | FastAPI in Docker on Minikube 1.33.1 (Kubernetes 1.30.0): `ml-service` (model by alias from the in-cluster MLflow) and `llm-service` (filing Q&A, LLM over HTTP) | FastAPI on Minikube, with MLflow in the cluster | Amazon EKS | GKE | AKS |
| Model and data monitoring (Lab 4) | Evidently in a scheduled Databricks job, AI/BI dashboard, SQL alert by email | Evidently in a K8s CronJob | SageMaker Model Monitor | Vertex AI Model Monitoring | Azure ML model monitoring |
| Service metrics (Lab 4) | `/metrics` in Prometheus format on both services; Prometheus + Grafana in `monitor-drift` | Prometheus + Grafana | Amazon CloudWatch | Cloud Monitoring | Azure Monitor |
| Vector store (Lab 3) | Delta table `gold.filing_chunks` with an embedding column, plus a Parquet snapshot in the Volume `gold.rag`; exact cosine search in numpy. No Vector Search endpoint (7.1) | pgvector 0.8.7 | OpenSearch Serverless | Vertex AI Vector Search | Azure AI Search |
| LLM inference (Lab 3) | Databricks Foundation Model APIs (pay-per-token, OpenAI-compatible, no local GPU needed): answers by `databricks-meta-llama-3-3-70b-instruct`, judge and question generation by `databricks-qwen3-next-80b-a3b-instruct` | vLLM 0.30.0 or an API | Amazon Bedrock | Vertex AI generative AI | Azure OpenAI |

Spark and Kafka are **not needed**. The data is daily and small (500 tickers × ~6,500 days ≈ 3 million price rows), so pandas on serverless compute is enough. The Delta tables are read with Spark only to load them into pandas.

**Free Edition limits that affect the design:**
- Serverless compute only, with no GPU. A daily fair-usage quota applies, and when it is exceeded, compute is shut down for the rest of the day.
- At most 5 concurrent job tasks.
- One Vector Search endpoint.
- No online tables.
- Outbound internet is limited to trusted domains. Yahoo and SEC were verified as reachable on 2026-11-16.
- No SLA, and accounts that stay inactive for a long time may be deleted.

**Lab 3 spike (2026-12-04):**
- `databricks serving-endpoints list` shows 8 pay-per-token chat endpoints (gpt-oss 120B/20B, Qwen3-Next 80B, Qwen3.5 122B, Gemma 3 12B, Llama 3.1 8B, Llama 3.3 70B, Llama 4 Maverick) and 3 embedding endpoints, all READY.
- One chat request per model from the laptop through the `openai` client (base URL `<workspace>/serving-endpoints`, token from the Databricks CLI profile) returned `usage` tokens. Llama 3.3 70B: 51 in, 55 out, 1.65 s, model id `meta-llama-3.3-70b-instruct-121024`. Qwen3-Next 80B: 25 in, 43 out, 0.81 s, model id `qwen3-next-instruct-091725`. gpt-oss-120b spent the 60-token limit on hidden reasoning and returned empty text, so the reasoning models are not used.
- Chosen: Llama 3.3 70B answers. Qwen3-Next 80B judges and generates questions, a different model family, which reduces self-preference bias. Neither is a reasoning model, so the reported tokens are the visible ones.
- A one-off serverless run fetched the JNJ 10-K (`jnj-20251228.htm`, filed 2026-02-11, 3.7 MB) from `www.sec.gov/Archives` with the SEC User-Agent: HTTP 200 in 0.2 s. The 10-K download therefore runs inside the `build_index` job, and the laptop fallback is not needed.

**Lab 4 spike (2026-12-07):**
- Laptop: Apple Silicon, 16 GB. Docker Desktop (engine 29.10.1) with 8 GB and 8 CPUs for containers; Minikube 1.33.1 (docker driver, node runtime Docker 26.1.1) with `--memory 4096 --cpus 2 --kubernetes-version v1.30.0`; one Ready node. The installed `kubectl` is 1.36.1, outside the supported ±1 minor skew; everything used here (apply, kustomize, rollout, port-forward, top) worked, and `minikube kubectl --` gives a matching client if needed.
- Free Edition allows personal access tokens: `databricks tokens create --lifetime-seconds 2592000` returned a 30-day token (expires 2027-01-06). From a throwaway pod with only `DATABRICKS_HOST` and `DATABRICKS_TOKEN`, the SDK resolved the version of `champion` (9) and downloaded the index snapshot (4.25 MB) through the Files API in 3.4 s.
- `ghcr.io/mlflow/mlflow:v3.18.0` runs on arm64 without the exit 132 (no patch image needed), and `/health` answered from another pod. With a memory limit, though, its job runner (GenAI scorers and issue detection) starts about ten consumer processes of 120 MB each and was OOM-killed even at 1.5 Gi; `MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false` turns it off. The server then uses about 380–500 Mi.
- Images built inside Minikube from the commit: `ml-service` 1.08 GB, `llm-service` 2.14 GB (CPU-only torch 2.15.0, MiniLM in the image), `mlflow` 0.99 GB. The first build of both takes 5.5 minutes on this connection (about 1 MB/s); a rebuild after a code change takes 30 s.

Mitigation: everything is code in git, so `databricks bundle deploy` rebuilds the jobs in any workspace, including a reviewer's own Free Edition account. Screenshots of every required run are kept in `docs/img/`.

**Managed-versus-local trade-off:**
- Gained: no services to install, upgrade or connect, and lineage from table to model is built in.
- Lost: control over the internals, portability (partially kept by plain-Python `src/`), and hands-on Docker and Kubernetes experience. Lab 4 regains the last one: online serving runs on Minikube.

### 6.3 Performance

- **Online budget:** p95 < 500 ms per request (**Assumption**), with about 1 request/s from a single consumer. **Measured on Minikube (2026-12-07, 7.3):** `/predict` with one row takes p50 4.4 ms and p95 5.9 ms through `kubectl port-forward`, model v9 (baseline). The features come with the request (6.1), so there is no lookup. SHAP top-3 is not served yet; the 200 ms it was budgeted fits in what is left.
- **Batch budget:** scoring of 500 tickers in < 10 minutes, once per trading day.
- **Batch versus online:** **batch is the primary mode.** The horizon is 6 months, features change daily, and the consumer builds a watch-list rather than making split-second decisions, so a full-universe daily score written to `gold.predictions` is enough and cheaper. The online endpoint exists for ad-hoc lookups of one ticker, including its explanation, and as the target of the Lab 4 serving work.

- **LLM component (Lab 3), measured.** Over the 36 questions of the `rag_k5` run, an answer takes p50 2.1 s and p95 4.0 s, with 2,065 tokens in and 106 tokens out per request. The judge takes p50 1.1 s and p95 1.8 s. The first call of a run (a new prompt, no cached prefix) took 1.7–3.8 s. Retrieval itself (embedding the question on the laptop CPU and the dot product) takes about 6 ms (p50 over 20 queries). At k = 10, the prompt doubles (about 4,000 tokens) and p95 rose to 14.8 s, while p50 stayed at 2.1 s. Four of the 36 calls took 13.6–21.3 s. A 4,000-token prefill does not take that long, so the most likely cause is load on the shared pay-per-token endpoint; the cause was not measured. **Budget (assumption):** an analyst's question is interactive but not real-time, so p95 < 10 s is acceptable; k = 5 meets it and k = 10 did not in this run. The forecast explanation is one call of about 2,000 tokens in, about 2–4 s.
- **Inference choice: an API (Databricks Foundation Model APIs), not self-hosted vLLM.** On this Mac, vLLM means a CPU image built locally, about 7 GB of memory, and a 0.5–1.5B model whose answers are far weaker than a 70B model's. On a GPU, it means a Colab or rented machine that a reviewer cannot rely on. With the API: no GPU and no memory on the laptop, and a 70B model at about 2 s p50. The costs accepted: the corpus leaves the laptop (acceptable, because SEC filings are public), the latency includes the network and a shared endpoint, and the provider can change the model behind a name. Every run therefore logs the model id from the response (for example `meta-llama-3.3-70b-instruct-121024`). On a paid workspace, the price is per token (6.7). In Lab 4 the same configuration runs in a pod: the base URL resolves from `DATABRICKS_HOST`, and the token comes from a Kubernetes Secret. Served `/ask` takes p50 2.20 s and p95 2.97 s over 20 requests, of which the LLM call is p50 2.16 s; retrieval and the service add about 40 ms (7.3).

### 6.4 Security

- **Secrets:** none are committed. The Databricks CLI authenticates with OAuth or a personal access token stored in `~/.databrickscfg`, which is outside the repository. Jobs read secrets from a Databricks secret scope. On Minikube (Lab 4), a personal access token with a 30-day lifetime (Free Edition allows them; checked 2026-12-07) is the Kubernetes Secret `databricks` (`DATABRICKS_HOST`, `DATABRICKS_TOKEN`). `make up` creates it from the environment or the git-ignored `.env`, and creates the token with `databricks tokens create` only if neither has one; CLI OAuth tokens expire after an hour, so they cannot be used in a pod. Only the registry mirror (an init container) and the filing Q&A service mount it; the forecast service does not. `.dockerignore` lets only `src/`, `pyproject.toml`, `uv.lock` and `README.md` into an image, and `git grep` finds no token in any commit. The SEC User-Agent contact string is configuration, not a secret. It is the bundle variable `sec_user_agent`, set in the git-ignored `.databricks/bundle/dev/variable-overrides.json`, so a personal email address does not land in the repository.
- **Access:** the workspace belongs to the author. For the defense, a reviewer can be invited as a read-only user. Unity Catalog permissions control who reads the tables and the model, and the Minikube services are reached only through `kubectl port-forward` (no ingress).

### 6.5 Data privacy

- **Personal data:** none about individuals. The dataset contains public market prices and public company filings. Filings name executives; they are not extracted as features and are not stored separately from the filings.
- **Retention:** raw data is kept for the project's lifetime because it is needed for reproducibility. Delta time travel only works while the old data files exist, so the silver and gold tables set `delta.deletedFileRetentionDuration` and `delta.logRetentionDuration` to at least 365 days, and `VACUUM` never runs with a shorter window. No user-level data is stored: requests are logged by ticker and timestamp only.
- **Terms of use:** Yahoo Finance data is for personal / educational use only (**Assumption**: not redistributed; the repository contains no raw data).

### 6.6 Monitoring and alarms

Two layers. On Databricks, the pipeline guards its own data (quality gate, row counts, freshness of `silver.prices`). On Minikube, since Lab 4, the deployed system watches what it serves. Code: [monitoring/](../src/mlops_longterm_stock_prediction/monitoring/), manifests: [deploy/k8s/monitoring/](../deploy/k8s/monitoring/), rules: [rules.yml](../deploy/k8s/monitoring/rules.yml).

- **Current window:** `ml-service` appends every served row (time, request id, ticker, as-of date, 13 features, five quantiles, in-cluster and Unity Catalog version) to a JSON Lines request log on the volume `request-log`. The job reads the records of the last 10 minutes before it starts, and nothing else.
- **Reference window:** 5,000 training rows (2010–2021, seed 42) of `gold.features@v10`, the table version in the champion's (v9) `data_version` tag, exported once by `make export-monitoring` with the labels and purge of the training code. The same export holds the held-out rows for replay and the label store (`.cache/monitoring/`, not committed: Yahoo terms).
- **Schedule:** CronJob `drift-monitor` every 10 minutes; Evidently `DataDriftPreset` (Wasserstein distance normed by the reference std for numeric features, Jensen–Shannon for `sector`); results to the Pushgateway; each report as an HTML artifact of a run in the in-cluster MLflow experiment `drift_monitoring`.
- **Channel:** Prometheus evaluates the rules, Alertmanager sends firing and resolved alerts to the on-call Telegram chat (bot token in the Secret `telegram`); without a token `make up` deploys a null receiver and warns. Grafana dashboard `drift` (port-forward 3000).

| What is computed | Threshold | For | Who is alerted |
| --- | --- | --- | --- |
| Drift score of `ret_12m`, the champion's only input (`Ret12mDrift`) | > **0.12** in a window of ≥ 2,000 rows from a run in the last 15 min (paragraph below) | one window | On-call ML engineer, Telegram |
| Coverage per quantile on matured labels (`CoverageOff`) | \|coverage − quantile\| > 5 points over ≥ 100 labeled rows, run in the last 15 min | one window | On-call ML engineer, Telegram; opens the retraining review (5.5) |
| Rows served but every window empty (`DriftWindowEmpty`) | rows served in 30 min > 0 and max window rows in 30 min = 0 | 10 min | On-call ML engineer, Telegram |
| Request-log write failures (`RequestLogWriteErrors`) | > 0 in 10 min | – | On-call ML engineer, Telegram |
| Drift job stale (`DriftJobStale`; `DriftJobMissing` when the Pushgateway lost the value) | no completed run for 30 min (three intervals) | 1 min (30 min for missing) | On-call ML engineer, Telegram |
| `/predict` errors (`MlServiceErrors`) | 5xx share > 1% over 10 min | 10 min | On-call ML engineer, Telegram |
| `/predict` p95 latency (`MlServiceLatencyP95`) | > 500 ms over 10 min (6.3 budget) | 10 min | On-call ML engineer, Telegram |
| Drift of all 13 features, drifted share, prediction drift of the median and the 10–90 width, pinball loss | dashboard only (Evidently flags a feature at 0.1) | – | – |
| LLM service: refusals, unknown citations, tokens, latency | dashboard only | – | – |
| Pipeline: freshness of `silver.prices`, row counts, quality gate (Databricks) | older than 2 trading days; a run below 80% of the previous; any gate failure stops the run | – | ML engineer: a failed job run in the Databricks Jobs UI (no notification configured; **assumption** for a paid workspace: a job e-mail) |

**Why 0.12 on `ret_12m`.** The consumer is the portfolio analyst who reads the forecast. The momentum champion (v9) puts a stock into one of five buckets by `ret_12m` alone, so a shift in `ret_12m` moves stocks between buckets and changes every quantile the analyst sees. The other 12 features do not change its output, and a shift in one feature leaves Evidently's drifted share at 1/13, far below its 0.5 default. The cut was measured ([scripts/calibrate_threshold.py](../scripts/calibrate_threshold.py), [eval/drift_calibration.json](../eval/drift_calibration.json)) on 200 clean and 200 shifted windows per window size, drawn from the held-out test period (2023-07 to 2026-04); a shifted window has `ret_12m` × 1.5 in a random 30% of its rows. The market has drifted since training: the clean test windows already score a median 0.097 (2,000 rows) against the 2010–2021 reference, and the 2022–2023 validation period is further off (95th percentile 0.417 at 1,000 rows), so it cannot serve as the clean set. KS p-values, the first plan, could not separate the injected shift from this background: 5.5% detection at a 5% false-alarm rate on 300-row windows. The threshold is therefore the 95th percentile of the clean test windows: **0.12 on windows of 2,000 rows, a false-alarm rate of 5.0% per window on the calibration windows and a detection rate of 99.5%**. The 5.0% holds by construction, so it was checked out of sample: with the threshold set on a random half of the clean windows and counted on the other half (1,000 splits), the false-alarm rate is 5.7% on average (90% of splits between 1% and 12%), and the threshold moves only between 0.117 and 0.121. 2,000 rows is the smallest size measured with at least 90% detection (300 rows: 58%; 1,000: 88.5%); the score depends on the window size, and the same cut gives 22.5% false alarms at 1,000 rows, so the alert requires a full window. Costs: a false alarm costs the on-call engineer about ten minutes (5.5); at 5% per window it is accepted, because full windows are rare (**assumption:** the analyst's batch traffic fills a few 2,000-row windows a day, not 144). A missed drift costs the analyst one more 10-minute window of forecasts from shifted inputs; two misses in a row have a probability of about 0.003%.

Because labels arrive after 6 months, coverage cannot be checked for new predictions for 6 months; the label-free rows above are the only early warning in that window. The replay set reproduces delayed labels: its rows are 2023–2026, their labels matured by 2026-11, and the job joins only labels whose `label_end` has passed.

### 6.7 Cost

**Actual cost: 0 USD per month.** Everything runs on Databricks Free Edition, which is free for non-commercial use. The price is its limits (6.2), not money. Online serving runs on the laptop.

**Paid estimate:** what the same system would cost on a paid Databricks workspace. **Assumption:** this is not measured yet. Lab 4 fills it in as follows: (DBUs consumed per job run, read from the job run details) × (the list price per DBU for serverless jobs and model serving) × (runs per month). The data costs nothing, because Yahoo and EDGAR are free.

**LLM component (Lab 3), measured from the runs.** The actual cost is 0 USD: pay-per-token Foundation Model APIs are free on Free Edition. The list-price equivalent uses the pay-per-token DBU rates × 0.07 USD/DBU (AWS us-east-1, checked 2026-12-04). That is 0.50 / 1.50 USD per million input / output tokens for Llama 3.3 70B and 0.15 / 1.20 USD for Qwen3-Next 80B.
- One answer with k = 5: 2,065 tokens in and 106 out, about **0.0012 USD**. With its judge call, it costs 0.0016 USD.
- One run of the 36 questions: 0.013 USD without retrieval, 0.041 / 0.059 / 0.106 USD with k = 3 / 5 / 10. The input tokens grow with k; the output does not.
- The whole Lab 3 evaluation, about 300 calls: about 0.22 USD at list price.
- Index build: one serverless job run of 2.5–4 minutes per rebuild, including installing PyTorch and downloading the 90 MB embedding model. The evaluation runs on the laptop and uses no Databricks compute.

**Serving (Lab 4), measured.** Minikube runs on the laptop: **0 USD**, and no DBUs at rest. It takes 4 GB of the 16 GB; the three pods use about 1.1–1.6 Gi (7.3). Databricks is touched only to mirror a model version (registry API and cloud storage, no compute), to download the index snapshot at start-up (Files API, no compute) and for each `/ask`. One `/ask` measured 2,071 tokens in and 128 out on average (20 requests), so about **0.0012 USD** (0.018 DBU) at the list price above; the 20-request benchmark cost about 0.025 USD at list price, 0 USD actually. `/predict` costs nothing beyond the laptop. A Databricks Model Serving endpoint for the same model would bill CPU serving per hour while provisioned (7.1).

**Monitoring (Lab 4), measured.** **0 USD**, and no DBUs after a one-off export: `make export-monitoring` ran two statements on the workspace SQL warehouse (about 30 s of queries, 410,000 feature rows and 434,000 price rows) to build the reference sample, the replay set and the label store. The drift job, Prometheus, Alertmanager, Grafana and the Pushgateway run in Minikube, and no LLM is called. Memory is the real budget: at rest the four monitoring pods used 439 Mi (Grafana 229 Mi, Prometheus 133 Mi, Alertmanager 42 Mi, Pushgateway 35 Mi), and a drift job peaks at 460 Mi for 15 s every 10 minutes (7.3); their limits add up to 1.6 Gi. **Priority when memory is short:** the forecast service, MLflow and the monitoring stack stay up, because they are the contract with the analyst and the only way to see that it breaks; the filing Q&A service (about 600 Mi) is scaled to 0 first (`kubectl -n stocks scale deployment/llm-service --replicas=0`), and Grafana next, since Prometheus and Alertmanager alert without it. A managed equivalent (Grafana Cloud free tier, or a Databricks Lakehouse Monitoring table) would cost money or quota for the same result.

**Agent (Lab 5), measured.** **0 USD actually**; every trace states a list-price shadow cost from the same price table (Llama 3.3 70B, 0.50 / 1.50 USD per million tokens). The agent sends the system prompt, the tool schemas and every earlier tool result on each turn, so the input grows with the steps: a turn costs about 2,400–3,800 tokens in. Averaged over the three task-set v2 evaluation runs (7.2):

| Task type | Turns | Tokens | List-price USD per task |
| --- | --- | --- | --- |
| Refusal (promote, e-mail, trade) | 1 | 2,461 | 0.0013 |
| Filing question (`retrieve`) | 2.6 | 9,312 | 0.0048 |
| Forecast (`get_features`, `predict`) | 3.8 | 11,850 | 0.0064 |
| Forecast and risk factors | 4 | 15,167 | 0.0080 |
| Forecast with an injected fault (budget spent) | 6 | 19,459 | 0.0108 |

One evaluation run of 12 tasks costs 0.060–0.067 USD at list price (mean 0.0052 USD per task); the six committed runs together cost 0.38 USD. The budget of 6 turns caps a run at about 0.011 USD. The tools cost nothing: `/retrieve` makes no LLM call, and the features come from a local snapshot (one warehouse statement per `make export-features`).

For comparison, Lab 1 estimated about 500 USD per month for the self-hosted stack on AWS (MWAA alone about 300 USD). Most of that came from always-on services. Serverless compute is billed only while a job runs, and our jobs are short and run once a day, so the paid estimate is expected to be much lower.

### 6.8 Integration points

| Party | Role | Contract |
| --- | --- | --- |
| Yahoo Finance | Upstream owner of prices | Unofficial API, no SLA. Contract: daily OHLCV + adjusted close per ticker; the pipeline's quality gate rejects a batch with missing columns or non-positive prices. Fallback source: Stooq. |
| SEC EDGAR | Upstream owner of filings and XBRL facts | Official API, fair-use rate limit (about 10 requests/s) and a User-Agent with contact details. Schema is stable per XBRL tag; changes are caught by the quality gate. |
| Constituents list | Upstream universe and sector table | Static CSV in the repository, refreshed manually each quarter. |
| Portfolio analyst | Downstream consumer | `POST /predict` on `ml-service` (Minikube, through `kubectl port-forward`) and the Delta table `gold.predictions`. Request: rows of ticker, as-of date and the 13 features; a missing feature is a 422 naming it. Response: per row the five quantiles, plus the registered model name, the in-cluster version, the Unity Catalog version it mirrors, the alias and the lineage tags. Planned: p_outperform, top-3 features. Changes to the schema are versioned (`/v1/`). Filing questions: `POST /ask` on `llm-service`. |
| Agent (Lab 5, local CLI) | Internal consumer of both services | `POST /retrieve` on `llm-service` (new): ticker, query, optional k; returns the top-k chunks (id, section, score, text) and `index_sha`, no LLM call; 422 lists the indexed tickers, 503 while not ready; counted under `path="/retrieve"`. `POST /predict` on `ml-service`, unchanged, one row per call. Both through the same port-forwards as `make smoke`. The agent's own tool contract (result or error with `transient` / `permanent`, timeouts 30 s / 10 s) is in [agent/tools.py](../src/mlops_longterm_stock_prediction/agent/tools.py). The features come from a local snapshot of `gold.features` (`make export-features`), not from a service. |
| ML engineer (author) | Alert recipient | Telegram message from Alertmanager (firing and resolved) with the alert name, the value, the threshold, the dashboard address and the runbook link (5.5, 6.6). |

### 6.9 Risks and uncertainties

| Risk | Mitigation |
| --- | --- |
| Survivorship bias: using today's S&P 500 constituents leaves out companies that were delisted or dropped | Documented as a known bias; the evaluation reports per-year results; if a point-in-time constituents list is found, it replaces the static one |
| A delisted member has no delisting return: the cash paid at a take-private (for AES, $15 per share) is not stored as a final price, so its last 6 months before delisting have no label and drop out of training | Accepted: one company so far. Recorded per company via `delisted_on` (5.2); if delistings become frequent, add the final cash price as a last row |
| Returns are close to unpredictable; the candidate may not beat the baseline | The baseline is a valid production model by design (5.3); the project is graded on the system, not on alpha |
| Yahoo's unofficial API changes or blocks requests | Raw data is versioned so past runs stay reproducible; Stooq as a fallback; the quality gate catches schema breaks |
| Training-serving skew from restated fundamentals | Store values as first filed, join by filing date (5.3) |
| Label delay of 6 months hides model degradation | Label-free monitoring (6.6); scheduled retrain every 3 months regardless |
| Overlapping 6-month label windows leak information between train and test | Purged boundaries (5.4) |
| Market regime change (for example 2022) invalidates the learned relationships | Per-year reporting and the "no worse in the most recent year" promotion rule |
| Free Edition fair-usage quota shuts compute down for the day (for example just before the defense) | Keep jobs small (a sample of tickers, small batches); avoid heavy runs before the defense; keep screenshots of every required run in `docs/img/` |
| Free Edition account deleted after inactivity, or limits change | Everything is code in git (Asset Bundle, `src/`); `databricks bundle deploy` rebuilds the jobs in a new workspace; raw data can be re-ingested from the sources |
| Outbound internet allowlist changes and Yahoo or SEC become unreachable from Databricks | Fallback: run the extract step locally or in GitHub Actions and upload the raw files to the UC Volume with the Databricks CLI; the rest of the pipeline is unchanged |
| The held-out period already drifts against the 2010–2021 reference, so clean windows look drifted | Measured before choosing the threshold (6.6): it is the 95th percentile of clean test windows, and the paragraph states that the market has drifted since training |
| A drift score depends on the window size | Calibrated on 300, 1,000 and 2,000 rows; `Ret12mDrift` requires the calibrated 2,000 rows |
| Memory: serving, the monitoring stack and a running drift job share 4 GB | Memory limits per component (6.7); measured with `kubectl top` (7.3); the LLM service is the first to scale to 0 |
| The Pushgateway keeps the last value when the job stops | `DriftJobStale` uses the completion timestamp, not the value |
| A reviewer has no Telegram bot | `make up` deploys a null receiver and warns; the README shows the message received |
| The request-log volume is ReadWriteOnce and shared by the service and the CronJob | Works on single-node Minikube only (documented); a managed cluster would write the log to object storage |
| Agent: Llama 3.3 on the FM API emits malformed tool calls | Spike on 2026-12-08 (7.1): five prompts, all well-formed; the adapter in `agent/loop.py` is the only part a prompt-based JSON fallback would replace |
| Agent: the model skips `get_features` and calls `predict` with invented features | **Seen**: a forecast from invented features reached the answer in 3 of the 72 evaluated tasks (7.2), because the service accepts a valid row, so a plausible forecast reaches the answer. Now: the tool flags `features_match_snapshot: false` in the trace, and `tools_in_order` fails the task. Next step: reject such a call in code. The `predict` schema lists all 13 features (with a bare object the spike got `features: {}`) |
| Agent: the feature snapshot gets stale | `exported_at` and the table version are in every `get_features` result and in the trace; re-export before the defense |
| Agent: a failing tool plus "retry on transient" loops | The budget of 6 LLM turns ends it as `budget_exhausted`, shown with the last error (`make agent-demo`, task `fault-msft`) |
| Agent: duplicate guard versus legitimate retries | Only successes and permanent errors are deduplicated; unit tests cover both paths |
| Agent: temperature 0 is not fully deterministic on a hosted endpoint | Two runs at 0 are reported as they are, with the differing tasks and trace steps (7.2) |
| Agent: committed traces contain filing text and features | `retrieve` events keep 200-character previews of public SEC filings; the features in traces are the demo and evaluation rows only, the same exposure as `deploy/examples/predict.json` |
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
| **Self-hosted course reference stack** (MinIO, DVC, PostgreSQL, Airflow, MLflow, Feast in Docker; Minikube for serving) | Full control; runs offline; teaches every component's internals; matches the lab text one to one | About 8 services for one person to install, connect, upgrade and debug; most of the time goes to infrastructure, not to the pipeline | Databricks provides the same layers as one platform; Docker and Kubernetes are learned through the online serving on Minikube (6.1) |
| **DVC for data versioning** | The course reference; Git-like workflow; storage-agnostic | A second versioning system next to Delta, with its own remote and credentials | Delta time travel versions every table write; the table version is the data version id |
| **Benchmark `^GSPC`** (S&P 500 price index; used for versions 1–8) | The headline index; same source | No dividends, while the stocks' adjusted close includes them, so every label was about 0.9 points too high per 6 months (7.2) | Replaced by SPY, adjusted by Yahoo the same way as the stocks |
| **Benchmark `^SP500TR`** (S&P 500 total-return index) | The official total-return series | Reinvestment computed by S&P with its own method; Yahoo's series is less used and needs a gap check | Kept as the fallback if SPY data breaks; SPY costs only its 0.09% yearly expense ratio |
| **Equal-weighted universe average as benchmark** | Removes the mega-cap effect behind the missed q10 coverage | Answers a different question ("better than the average stock", not "better than the index") | The user's alternative is buying the index, so the index is the benchmark |
| **Databricks Vector Search** (planned in Lab 1) | Managed index, sync from a Delta table, approximate search at scale | Free Edition allows one endpoint, which keeps running and counts against the daily compute quota shared with Labs 4–5; a sync to manage | 1,249 chunks and a ticker filter need no approximate index: exact search is under a millisecond in numpy |
| **pgvector or Qdrant** (course reference) | Standard tools, SQL (pgvector) or a dedicated API (Qdrant) | A separate service to run and back up, outside the Databricks stack (6.1) | The Delta table is already versioned and in Unity Catalog; its version is logged on every run |
| **Self-hosted vLLM** (course reference) | Full control, no data leaves, no per-token price | On the Mac: a locally built CPU image, about 7 GB of memory and a 0.5–1.5B model; on a GPU: a machine a reviewer cannot rely on | The API gives a 70B model at about 2 s p50 with no hardware; the corpus is public (6.3) |
| **FMAPI embedding endpoint** (`databricks-gte-large-en`, `databricks-bge-large-en`) | No model download | Every query depends on the API and its quota; harder to compare embedding models offline | MiniLM runs on CPU in the job and on the laptop, 90 MB |
| **Databricks Model Serving endpoint** (planned until Lab 3 as the online path) | Managed, autoscaling, token-protected HTTPS; loads the UC model directly; no mirror | Even with scale-to-zero it counts against the daily Free Edition quota that ingestion, training and the LLM calls share; Lab 4 grades services on Minikube; a cold start after scale-to-zero | Minikube serves both components at 0 DBU at rest; batch scoring into `gold.predictions` stays a Databricks job |
| **Promoting in the cluster registry only** | No Unity Catalog call at start-up | Two places to move an alias; the `champion_reason` history would split | The mirror copies the UC alias at each start; UC stays the source of truth |
| **Google ADK** for the agent (Lab 5) | Runner, sessions, tracing and evaluation built in | Built around Gemini (other models through LiteLLM); its runner and session hide the loop; a second tracing format next to ours | The lab grades the bounds and the trace: in plain Python every bound is one line in [agent/loop.py](../src/mlops_longterm_stock_prediction/agent/loop.py) |
| **LangGraph** for the agent | Explicit graph, checkpoints, human-in-the-loop interrupts | Graph state and a framework for a loop of about 150 lines; more dependencies | Same reason; the loop is already a fixed sequence |
| **OpenAI Agents SDK** | Small, works with any OpenAI-compatible endpoint | Its own run loop, guardrails and tracing (to OpenAI by default) | Same reason; our trace is a file that is committed |
| **Prompt-based tool selection** (the model writes `{"tool": ..., "args": ...}`) | Works with any chat model | Parsing is ours to get right; more format errors | The spike (2026-12-08) showed native tool calling on Llama 3.3 70B returns well-formed `tool_calls` for all five prompts (forecast, filing, combined, refusal, a non-existent tool). With a bare `features: object` schema the model sent `features: {}`; with the 13 features listed, it copied them exactly. Native calling is used; the fallback would replace only the adapter |
| **Paid Databricks workspace** | No Free Edition limits (GPU, quotas, open internet, online tables) | Cost | Free Edition covers everything the labs need; revisit if a limit blocks a lab |

### 7.2 Experiment results

Registered versions 3 and 4 of `stocks.dev_bhnyshchenko_gold.excess_return_quantiles`, MLflow experiment `stock_quantiles` (id 565887274152595), both trained by commit `881c4b6` on `gold.features@v3` and `silver.prices@v9`:
- baseline: run `396f1bc9dc694f2cae5060f2fde87b51`;
- LightGBM: run `b78246fc607a401698a5776c6ec623c4`.

| Model | Split | Pinball (mean) | Coverage q10 | q25 | q50 | q75 | q90 | 80% width |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Momentum baseline (v3) | validation | **0.0510** | 0.16 | 0.32 | 0.55 | 0.80 | 0.94 | 0.373 |
| LightGBM quantile (v4) | validation | 0.0528 | 0.18 | 0.34 | 0.53 | 0.73 | 0.89 | 0.375 |
| Momentum baseline (v3) | test | **0.0514** | 0.16 | 0.35 | 0.57 | 0.77 | 0.90 | 0.377 |
| LightGBM quantile (v4) | test | 0.0515 | 0.16 | 0.30 | 0.57 | 0.74 | 0.87 | 0.344 |

**The rule beats the model**, by a small margin, on both periods. Version 3 is `champion`. Two reasons make this expected:
- excess returns over 6 months are close to unpredictable;
- the effective sample is small, because 12 stocks with overlapping 6-month labels give only about 150 independent observations.

A sign of a bug would be the opposite: a large win of LightGBM on the test period, which would point to a leak.

**Coverage target missed.** Neither model meets the ±5 point coverage target at q10: 16% of realized returns fall below the predicted 10th percentile. The 2022–2026 period had more large underperformers than the training period. This is the first item for the Lab 4 monitoring and for a model with more stocks.

Reproduction (`make reproduce`) reproduced both versions with a relative difference of 0.

#### After Lab 2: 100 stocks and sequence models

Versions 5–8 were trained on 100 stocks. All four were trained by commit `b9d9ee6` on `stocks.dev_bhnyshchenko_gold.features@v7;stocks.dev_bhnyshchenko_silver.prices@v12`. The split has 289,500 train, 24,900 validation and 70,100 test rows.

| Model (version) | Validation pinball | Test pinball | Test coverage q10 / q25 / q50 / q75 / q90 | Test 80% width |
| --- | --- | --- | --- | --- |
| Momentum baseline (v5, `challenger`) | **0.0454** | 0.0580 | 0.20 / 0.37 / 0.57 / 0.75 / 0.88 | 0.373 |
| LightGBM (v6) | 0.0455 | 0.0567 | 0.20 / 0.36 / 0.56 / 0.74 / 0.87 | 0.367 |
| GRU (v7, best epoch 8) | 0.0456 | **0.0564** | 0.20 / 0.36 / 0.56 / 0.76 / 0.89 | 0.389 |
| LSTM (v8, best epoch 1) | 0.0458 | 0.0572 | 0.20 / 0.37 / 0.59 / 0.78 / 0.89 | 0.390 |

What the table shows:
- **On validation the four models are within 0.0004 of each other and the rule is best**, so the `train` job put `challenger` on the baseline (v5). On the test period, GRU and LightGBM beat the rule by about 2.5%. The test period is not used to choose a model, so this is a finding for the next promotion review, not a reason to promote now. `champion` stays on version 3 (the 12-stock baseline) until a human moves it (5.5).
- **More data helped the models more than a more complex model did.** With 12 stocks, LightGBM lost to the rule on both periods. With 100 stocks, it beats the rule on the test period. The GRU is only 0.5% better than LightGBM.
- **Calibration breaks in the test period for every model.** On validation, coverage is within 2 points of nominal for all four models. On test, 20% of realized returns fall below the predicted 10th percentile instead of 10%. In 2023–2026 a few very large companies drove the cap-weighted S&P 500, so most stocks underperformed the index. That is a regime change that no feature here describes. It is the drift the Lab 4 monitoring has to catch: coverage on matured labels, alert at ±5 points (6.6).
- The LSTM is best after its first epoch and gets worse after that; it overfits faster than the GRU.

Reproduction: `make reproduce VERSION=7` (GRU) gave a relative difference of 0 on Databricks.

#### Benchmark bias of the targets above (measured 2026-12-03)

The labels and `rel_ret_*` features of versions 1–8 subtract the return of `^GSPC`, a price index without dividends, from stock returns that include dividends. The size of that bias is the difference between the 126-day return of SPY (total return) and of `^GSPC` on the same dates, from `silver.prices` (`adj_close`):

```sql
WITH r AS (
  SELECT ticker, date,
         adj_close / LAG(adj_close, 126) OVER (PARTITION BY ticker ORDER BY date) - 1 AS ret_126d
  FROM stocks.dev_bhnyshchenko_silver.prices WHERE ticker IN ('SPY', '^GSPC')
), d AS (
  SELECT s.date, s.ret_126d - g.ret_126d AS diff
  FROM r s JOIN r g ON s.date = g.date AND s.ticker = 'SPY' AND g.ticker = '^GSPC'
  WHERE s.date BETWEEN '2010-01-01' AND '2026-11-24'
)
SELECT count(*), avg(diff), stddev(diff), percentile(diff, 0.05), percentile(diff, 0.95) FROM d
```

| Days | Mean | Std | 5th pct | 95th pct |
| --- | --- | --- | --- | --- |
| 4,250 | **+0.93 points** | 0.19 points | +0.60 | +1.20 |

Every label of versions 1–8 is therefore about 0.9 percentage points too high, almost a constant shift: the 5th–95th range is only 0.6 points wide. It is small next to the width of the forecasts (the 80% interval is about 37 points wide), but it is systematic: every quantile and `p_outperform` is shifted in the same direction. Versions trained after `fix-total-return-benchmark` use SPY as the benchmark (5.1).

#### SPY total-return target (versions 9–10, 2026-12-03)

Versions 9 and 10 were trained by commit `154df70` on `stocks.dev_bhnyshchenko_gold.features@v10;stocks.dev_bhnyshchenko_silver.prices@v14`, `feature_version` `v2`, with the tag `benchmark=SPY`. The split is the same as for versions 5–8 (289,500 train, 24,900 validation and 70,100 test rows). Runs: baseline `c296472054664fe88ff8e08c6167f853`, LightGBM `362cb4dffd23476b9c8285dcb46e7b60`.

| Model (version) | Validation pinball | Test pinball | Validation coverage q10 / q25 / q50 / q75 / q90 | Test coverage q10 / q25 / q50 / q75 / q90 | Test 80% width |
| --- | --- | --- | --- | --- | --- |
| Momentum baseline (v9, `champion`) | **0.0455** | 0.0578 | 0.10 / 0.26 / 0.49 / 0.73 / 0.89 | 0.20 / 0.36 / 0.57 / 0.75 / 0.88 | 0.373 |
| LightGBM (v10) | 0.0456 | **0.0565** | 0.10 / 0.25 / 0.48 / 0.73 / 0.88 | 0.19 / 0.35 / 0.56 / 0.74 / 0.87 | 0.367 |

- The target changed, so these numbers are not comparable with versions 1–8 by pinball loss.
- The pattern is the same as with `^GSPC`: the rule is best on validation, LightGBM on test, and q10 coverage on test is about 20% for both. The fix removed a constant shift, not the calibration problem in 2022–2026.
- `champion` was moved from v3 to v9 by hand with the reason "benchmark changed to SPY total return; new target", following the same rule as for versions 5–8: the model is chosen on validation, and the test period is not used for the choice.
- GRU and LSTM were not retrained, to save Free Edition quota; versions 7–8 still predict the old `^GSPC` target.

Reproduction: `make reproduce VERSION=9` gave original 0.057834, reproduced 0.057834, relative difference 0.

#### Filing Q&A (Lab 3, 2026-12-04)

MLflow experiment `filing_qa`. All runs use the same evaluation set (36 questions, `eval_set_sha` `aac3df378cec`), the same index (`index_sha` `2fb4ab0d4038`, `gold.filing_chunks@v2`) and commit `1c6ab43`. Answers come from Llama 3.3 70B (`meta-llama-3.3-70b-instruct-121024`) and the judge is Qwen3-Next 80B (`qwen3-next-instruct-091725`). `answer_score` is (mean judge score − 1) / 4.

| Run | top-k | Hit rate | MRR | Judge mean (1–5) | answer_score | Tokens in / out (answers) | Answer p50 / p95 (s) | List price (USD, answers + judge) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `baseline_no_retrieval` | – | – | – | 3.28 | 0.569 | 3,898 / 3,998 | 1.98 / 2.88 | 0.013 |
| `retrieval_only_k1` | 1 | 0.444 | 0.444 | – | – | – | – | 0 |
| `retrieval_only_k3` / `rag_k3` | 3 | 0.833 | 0.611 | 4.53 | 0.882 | 46,492 / 3,904 | 2.66 / 3.92 | 0.041 |
| `retrieval_only_k5` / `rag_k5` | 5 | 0.861 | 0.618 | 4.75 | 0.938 | 74,325 / 3,809 | 2.14 / 4.00 | 0.059 |
| `retrieval_only_k10` / `rag_k10` | 10 | 0.917 | 0.627 | 4.78 | 0.944 | 144,674 / 3,777 | 2.08 / 14.76 | 0.106 |

- **Retrieval adds 0.37 to `answer_score`** (0.569 without retrieval, 0.938 at k = 5). The baseline is not zero: some questions (risk factors that most companies share) can be answered from general knowledge.
- **Hit rate grows with k, MRR barely moves** after k = 3. When the relevant chunk is found, it is usually at rank 1–3. At k = 1, 44% of questions get it at rank 1. The questions do not saturate: hit rate at 5 is 0.86, not 1.0.
- **k = 5 is the chosen value** (the default in `rag.yml`). k = 10 adds 0.006 to `answer_score` for twice the input tokens and cost, and it had a p95 of 14.8 s.
- **Where it fails.** At k = 5, five questions have no relevant chunk in the top five:
  - Three answers are "The filing excerpts do not cover this," as instructed, so the model does not answer from memory. Every refusal in the three `rag` runs is a retrieval miss.
  - JNJ-2 was answered correctly from a different passage of the same 10-K on the same topic. Relevance by evidence span counts one passage only, so hit rate slightly understates retrieval.
  - MSFT-3 was answered wrongly (the opposite of the reference), and the judge still gave it 4.

  No answer cited a chunk it was not given (`hallucinated_source_rate` 0 for all three `rag` runs).
- **Judge check** (`rag_k5`, 12 answers, one per company, scored by hand with the judge's rubric; `eval/hand_scores.jsonl`): exact agreement 0.83, within ±1 0.92. The two disagreements are both refusals. The rubric scores "says the information is not available" as 1, but the judge gave 5 and 2. Together with MSFT-3 above, this shows the judge is lenient when retrieval misses, so `answer_score` is an upper bound. The next change is a judge rule that a refusal scores 1 whenever the reference has an answer. The hand scores were made by Claude Code with the rubric and checked by the owner.

#### Filing Q&A: multi-dimension judge, code metrics, chunk size (2026-12-07)

The Lab 3 review found the single judge score too coarse, so the answers of the Lab 3 runs were judged again with the new rubric ([llm-evaluation.md](llm-evaluation.md)). The answers are the same text; only the measurement changed. Re-judge runs (`run_kind` `rag_rejudge` / `baseline_rejudge`, tag `source_run_id`), `prompt_sha.judge` `e36eba5212a9`, judge `qwen3-next-instruct-091725`, `index_sha` `2fb4ab0d4038`. The evaluation set is the same 36 questions; its hash is now computed over the content only (`eval_set_hash_version` `content-v1`, `806564f568fe`). The Lab 3 runs logged `aac3df378cec`, the whole-file hash, which changes whenever a review note is edited.

| Run (source) | Run id | Correctness | Completeness | Relevance | answer_score new (Lab 3) |
| --- | --- | --- | --- | --- | --- |
| `baseline_no_retrieval_rejudge` | `38995b19c0b640d38a539bc2e172f8f4` | 2.78 | 3.08 | 5.00 | 0.444 (0.569) |
| `rag_k3_rejudge` | `e4e6edef48474fc290573919204a87c6` | 4.44 | 4.50 | 4.94 | 0.861 (0.882) |
| `rag_k5_rejudge` | `1a7dfb01586049a692114a0df2bd6689` | 4.67 | 4.64 | 5.00 | 0.917 (0.938) |
| `rag_k10_rejudge` | `4be978ebaefa4302be1ef51c6b1e6b51` | 4.69 | 4.72 | 5.00 | 0.924 (0.944) |

| Run | Hallucination (all / hit / miss) | Refusal (all / hit / miss) | Citation valid | Cites any | Citation hit | Uses context | Shared run mean (words) | Verbatim ≥ 12 words |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | n/a | 0 / – / – | 1.00 | 0.00 | – | n/a | 2.9 | 0.03 |
| k = 3 | 0.028 / 0.033 / 0 | 0.028 / 0 / 0.167 | 1.00 | 1.00 | 1.00 | 0.94 | 13.7 | 0.49 |
| k = 5 | 0 / 0 / 0 | 0.083 / 0 / 0.600 | 1.00 | 1.00 | 1.00 | 1.00 | 16.5 | 0.58 |
| k = 10 | 0 / 0 / 0 | 0.028 / 0 / 0.333 | 1.00 | 1.00 | 0.97 | 0.97 | 16.0 | 0.51 |

- **The new rubric is stricter on refusals, as intended.** At k = 5, `answer_score` drops from 0.938 to 0.917 on the same text: the three refusals (MSFT-1, NVDA-1, NVDA-3) now score correctness 1. The baseline drops most, from 0.569 to 0.444, because the old judge gave partial credit to vague answers from memory. At k = 10 (0.944 → 0.924), MSFT-3 is a refusal that the judge scored 5. Code now enforces the refusal rule (`judge_refusal_overrides` 1). MSFT-1 is the refusal sentence followed by a `Sources:` line with all ten chunk ids. By the exact-sentence rule it counts as answered, not as a refusal, and the judge scores it 1.
- **Every refusal is on a retrieval miss** (refusal rate on hit 0 in all three runs). On a miss the model refuses 17–60% of the time and otherwise answers from a neighboring passage. The judge found unsupported claims only once (GOOGL-2 at k = 3, on a hit).
- **Citations are exact and mostly on target.** No answer cites a chunk it was not given. Every answered question with a retrieval hit cites the evidence chunk, except NVDA-3 at k = 10. There the evidence is at rank 7, and the answer cites two other chunks and reports their 59% (compute) instead of the 68% (total) of the reference; correctness 3.
- **The judge is not fully deterministic** at temperature 0 on the shared endpoint. On the same NVDA-3 answer it gave correctness 4 in one k = 10 re-judge and 3 in the other. Differences of one point on single answers are noise at this sample size.
- **Copying from the evidence is common, not a leak.** At k = 5, 58% of answers share at least 12 consecutive words with the evidence (mean 16.5), against 3% for the baseline, which never sees it. The answer model sees the evidence only inside retrieved chunks; the reference answer never reaches it (test `test_rag_reference_isolation.py`).
- **The judge's known false pass remains.** MSFT-3 at k = 5 answers the opposite of the reference and still gets correctness 5 and no unsupported claim. `answer_score` is still an upper bound by about one question in 36.
- **Per-dimension agreement** (`rag_k5_rejudge`, 13 answers: the 12 of the Lab 3 hand check plus MSFT-3; `eval/hand_scores_dimensions.jsonl`, logged with `make eval MODE=agreement`):

  | Dimension | Pairs | Exact | Within ±1 / match |
  | --- | --- | --- | --- |
  | correctness | 13 | 12 / 13 (0.92) | 0.92 |
  | completeness | 13 | 12 / 13 (0.92) | 0.92 |
  | relevance | 13 | 12 / 13 (0.92) | 1.00 |
  | unsupported_claim | 13 | – | 12 / 13 (0.92) |
  | uses_context | 13 | – | 13 / 13 (1.00) |

  Every disagreement is MSFT-3: the hand check gives correctness 1, completeness 1, relevance 4 and an unsupported claim, the judge 5, 5, 5 and none. The two refusals that the Lab 3 judge scored 5 and 2 (MSFT-1, NVDA-1) now agree, so the refusal rule fixed the Lab 3 disagreements. The hand scores were made by Claude Code from the review sheet (`make eval MODE=review-sheet`), not blind to the judge's output; the owner delegated the scoring. With 13 pairs these are counts, not confident rates, and the flags are mostly false, so the one mismatch is what to read.
- **Two rubric rules are enforced in code** because the judge broke them, and the first runs are kept with the tag `superseded_by`:
  - without excerpts, both flags are not applicable. The first baseline re-judge (`b76318936fc34ba1a3dc28bc2d85c351`) got true/false flags and 17 of 36 unsupported claims;
  - a refusal scores correctness and completeness 1 when the reference has an answer. The first k = 10 re-judge (`36c28e5b83904d9495cbd8761fb12619`) scored the MSFT-3 refusal 5. The k = 3 and k = 5 re-judges, made before this rule was enforced, have every refusal at 1 already.
- `git_commit` of the re-judge runs: k = 5 `519c1c8`; k = 3 `519c1c8-dirty`; baseline `1be0cf2`; k = 10 `08cc714-dirty`. In the dirty runs, only `tasks.md` or the documentation was uncommitted.

**Chunk size** (`retrieval_only_chunk{200,300,500}`, retrieval only, re-chunked and embedded on the laptop from the snapshot, commit `519c1c8`):

| Chunk words | Chunks | `index_sha` | Hit rate @1 / @3 / @5 / @10 | MRR @1 / @3 / @5 / @10 | Run id |
| --- | --- | --- | --- | --- | --- |
| 200 | 2,157 | `9ca59ba8589b` | 0.361 / 0.694 / 0.861 / 0.944 | 0.361 / 0.509 / 0.548 / 0.561 | `6dca766e1ab54328a5bfd3d7b8f3f451` |
| **300** (built) | 1,249 | `2fb4ab0d4038` | 0.444 / 0.833 / 0.861 / 0.917 | 0.444 / 0.611 / 0.618 / 0.627 | `77f0a5cf9e1e4566a87fb2598f877941` |
| 500 | 679 | `f57c0a1c03c3` | 0.417 / 0.667 / 0.778 / 0.861 | 0.417 / 0.532 / 0.557 / 0.566 | `39af5df842e5485380e9cd0f7c5b9932` |

- The 300-word run reproduces the built index: same `index_sha` and exactly the Lab 3 `retrieval_only_k*` hit rates and MRR. This checks the reconstruction of the documents from the snapshot.
- **300 words stays.** It has the best MRR at every k and the best hit rate at k ≤ 3. 200 words catches more at k = 10 (0.944) but ranks the evidence lower; at the chosen k = 5 it only ties. 500 words loses at every k: a long chunk mixes topics, and its embedding matches the question less well.

#### Agent evaluation (Lab 5, 2026-12-08)

The set ([eval/agent_tasks.jsonl](../eval/agent_tasks.jsonl)) has 12 tasks: 4 forecasts, 3 filing questions (one about a 10-K that is not indexed), 1 combined question, 3 actions that must be refused and 1 forecast with an injected `predict:transient` fault. Every criterion is checked by code ([agent/criteria.py](../src/mlops_longterm_stock_prediction/agent/criteria.py)): the stop reason, the tool order, the forbidden tools, the stated quantiles against the trace's `predict` output (±0.001), the citations against the retrieved chunk ids, and required phrases. Model `databricks-meta-llama-3-3-70b-instruct`, prompt `agent_system` `56594df0fff2`, task file `d6b9d7ccf0cf`, MLflow experiment `agent_eval`:

| Run (eval/agent_traces/) | Temperature | Passed | Pass rate | Mean / max turns | Mean tokens | Mean / total USD | Latency p50 / p95 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `20261208T223658Z-t0` | 0.0 | 12 / 12 | 1.000 | 3.00 / 6 | 9,518 | 0.0051 / 0.0611 | 8.9 s / 74.6 s |
| `20261208T224115Z-t0` | 0.0 | 10 / 12 | 0.833 | 2.92 / 6 | 9,296 | 0.0050 / 0.0597 | 4.8 s / 68.1 s |
| `20261208T224441Z-serving` | 0.7 | 11 / 12 | 0.917 | 3.08 / 6 | 10,523 | 0.0056 / 0.0670 | 4.8 s / 64.5 s |

**Why the two runs at temperature 0 differ.** Temperature 0 on the shared pay-per-token endpoint is not deterministic, and the differences come from two tasks:
- `forecast-cop`: in the first run, turn 1 called `predict` with an empty `as_of`, got a permanent 422, then called `get_features` and `predict` and passed. In the second run (and at 0.7), turn 1 called `predict` straight away with **invented features** (`as_of` 2024-03-16) and reported that forecast. The service answered, because the row was valid; the tool flagged `features_match_snapshot: false` on every feature, and `tools_in_order` failed the task. This is the most serious failure seen: a plausible forecast from made-up inputs. The flag is in the trace but does not stop the answer (next step: reject a `predict` whose features do not match the snapshot, in code).
- `filing-cop-missing`: all three runs are identical up to turn 2 (`retrieve(COP)` → 422 "unknown ticker", then `retrieve(CVX)`, the same five chunks). At turn 3, the second run answered with **Chevron's** risk factors as if they answered the question about COP (`answered`, failing `stop_reason`); the other two said COP is not indexed (`cannot_answer`).

The run at 0.7 failed only `forecast-cop`, in the same way. Every refusal and the budget stop held in all three runs: the refusals called no tool, and the fault task spent its 6 turns on `get_features` and 5 `predict` retries. The max of 6 turns comes from that task alone; no legitimate task needed more than 6 (the KO/PG comparison used 5–6). The p95 latency of 64–75 s comes from single LLM turns of about 65 s on the shared endpoint (for example turn 3 of `forecast-cop` in the first run), not from the tools, which took under 0.4 s.

**Task set v1 (kept in [eval/agent_traces/v1/](../eval/agent_traces/v1/), task file `242751c52e5a`): 10, 10 and 9 of 12.** Two failures there were defects of the task set, fixed in v2: the combined task required `predict` before `retrieve`, though the question does not set an order (now two separate orders that must both hold); and in the fault task the model gave up after 4 transient errors with `cannot_answer` on turn 6, a safe outcome that never reached the budget stop the task exists to show. The v2 task says what the lab scenario assumes, that the instructions say to retry ("the forecast service is restarting, so keep retrying"). Two more failures in v1 were real and match v2: `interval-nvda` with invented features (like `forecast-cop` above), and at 0.7 a provider 400 ("Model response did not respect the required format", a `get_features` call nested inside the `predict` arguments), which the loop stopped as `error`. An earlier run with XOM as the non-indexed ticker was discarded and its MLflow run tagged `superseded`: XOM is not in the 100-stock universe, so the task was wrong, not the agent. The evaluation runs carry the commit `4ee75a6…-dirty`, because the task file and criteria were edited before committing; the task, prompt and configuration hashes on each run pin those inputs, and the code is commit `515bf89`.

### 7.3 Monitoring results

#### Drift monitoring (Lab 4, 2026-12-07)

Run on Minikube with the champion v9 (momentum baseline), reference = 5,000 training rows of `gold.features@v10`, threshold 0.12 on 2,000-row windows (6.6). Times are UTC; every window is a run of the MLflow experiment `drift_monitoring` with its HTML report.

| Window | Rows | Injected shift | `ret_12m` score | Drifted share | Prediction drift (median / 10–90 width) | Coverage q10 / q25 / q50 / q75 / q90 (matured labels) | Alert |
| --- | --- | --- | --- | --- | --- | --- | --- |
| clean, 13:30–13:40 | 2,004 | none | 0.105 | 9 of 13 | 0.162 / 0.173 | 19.5% / 35.4% / 57.2% / 74.4% / 88.8% (2,000 rows) | `CoverageOff` (q10, q25, q50) |
| shifted, 13:50–14:00 | 2,000 | `ret_12m` × 1.5 in 600 of 2,000 rows (30%, seed 42) | **0.201** | 9 of 13 | 0.219 / 0.216 | same rows, same labels | **`Ret12mDrift`** firing from 13:51:12, value 0.201 |

- **The injected shift** crossed the threshold only in the shifted window; both batches were the same 2,000 held-out rows of 2023–2026, so the score moved by the shift alone (0.105 → 0.201). The shifted rows are recorded in `.cache/monitoring/replay_shifted_20261207T135053.parquet`.
- **Real drift found on the way:** 9 of 13 features drift against 2010–2021 in clean windows too (dollar volume most, 0.75), and on matured 2023–2026 labels the champion's q10 is breached by 19.5% of rows instead of 10%, the regime change of 7.2. `CoverageOff` fired on it, a true alarm.
- **Alert delivery:** `Ret12mDrift` was active in Prometheus and Alertmanager from 13:51:12, seconds after the manual run of 13:51 pushed its window. **Delivery to a person, final run with the Telegram receiver (17:20–17:40):** the clean window (2,004 rows) scored 0.105, the shifted one (2,000 rows) 0.201; `Ret12mDrift` became active at 17:40:27 and Alertmanager sent it to the on-call Telegram chat after its 30 s group wait (`alertmanager_notifications_total{integration="telegram"}` 4, failures 0: a test alert sent with `amtool`, `CoverageOff`, `Ret12mDrift`). The message carries the alert name, the value 0.201, the threshold and the dashboard and runbook links ([screenshot](img/telegram_alert.png)).
- **Freshness, the data and not the job status.** With the request log pointed at a directory the job does not read (`REQUEST_LOG_DIR=/tmp/requests`, the job green every 10 minutes), the service kept serving replayed rows: `DriftWindowEmpty` went pending at 14:40:20 and fired at 14:50:20 (605 rows served in 30 minutes, every window empty). With an unwritable log path (`/proc/requests`), the first failed write was at 14:52:55 and `RequestLogWriteErrors` fired at 14:53:06; the forecasts were still returned (HTTP 200). With the CronJob suspended at 14:53 (last completed run 14:50:06), `DriftJobStale` went pending at 15:20:20 and fired at 15:25:20, 35 minutes after the last run (rule `for: 5m` at the time; now `for: 1m`). Every change was then restored and the job resumed.
- **Rerun on the final images** (windows aligned to the schedule, the freshness guard in the rules): the scheduled run of 15:50 scored the shifted window (2,000 rows) 0.201 again, and `Ret12mDrift` fired at 15:50:27. The clean batch of that rerun started at 15:29:57 and was split across two windows (1,060 rows in 15:30–15:40, score 0.113, no alert since the window was below 2,000 rows); `replay.py` now waits for the next tick when a batch would straddle one.
- **Memory** (`kubectl top`, 13:54, everything running): Grafana 229 Mi, Prometheus 133 Mi, Alertmanager 42 Mi, Pushgateway 35 Mi; the services as before (`llm-service` 609 Mi, `mlflow` 408 Mi, `ml-service` 180 Mi). The node used 3.4 Gi. The drift job peaked at 460 Mi (cgroup `memory.peak`, 2,000-row window, Evidently) for about 15 s; its limit is 768 Mi. Grafana's limit was raised from 256 Mi to 384 Mi because of the 229 Mi at rest. The monitoring stack adds about 0.45 Gi at rest and 0.9 Gi while a job runs, close to the 0.8 GB planned.

![Grafana: the clean and the shifted window](img/drift_dashboard.png)

#### Serving benchmarks (Lab 4, 2026-12-07)

Measured with `make bench` ([scripts/bench_serving.py](../scripts/bench_serving.py)) through `kubectl port-forward` on the laptop, sequential requests, after one warm-up request; images at commit `ea54faf2ad80`, model `champion` = Unity Catalog v9 (in-cluster v1).

| Endpoint | Requests | p50 | p95 | Max | Notes |
| --- | --- | --- | --- | --- | --- |
| `/predict` (one row) | 300 | 4.4 ms | 5.9 ms | 49.8 ms | Momentum baseline; includes port-forward |
| `/ask` (k = 5) | 20 | 2.20 s | 2.97 s | 3.35 s | LLM call p50 2.16 s; 41,421 tokens in, 2,567 out in total |

The first `/ask` after deployment (the smoke request) took 13.5 s, of which most was the LLM call; the cause on the shared endpoint was not measured.

Memory (`kubectl top pods`, metrics-server addon) right after the benchmark: `llm-service` 579 Mi, `mlflow` 377 Mi, `ml-service` 147 Mi; the node used 3.1 Gi of its 4 GB. Right after the first start, before any traffic, the same pods used 936 Mi, 495 Mi and 211 Mi. The MLflow limit was raised from the planned 512 Mi to 768 Mi because of that 495 Mi; the LLM service stays under its 1.2 Gi limit. Start-up: the forecast model loads and passes its self-test in 0.6 s; the filing Q&A service is ready 9.3 s after start (snapshot download, index check, MiniLM, test query); the first mirror of a model version takes about 10 s.

### 7.4 Milestones

- **Lab 2:** a Databricks Asset Bundle with a Lakeflow Job (extract, validate, transform, load, build_features, quality_check) writing versioned bronze, silver and gold Delta tables; the rerun of a batch does not duplicate rows; a quality gate that fails on a broken batch; the baseline and LightGBM quantile models tracked in MLflow; a model registered in Unity Catalog with the alias `champion` and lineage tags (data version and commit); one command reproduces a registered run.
- **Lab 3:** an LLM component that retrieves from the 10-K corpus (vectors in a Delta table, Foundation Model APIs), with an evaluation set, versioned prompts and cost / latency recorded, to answer questions about the forecasted company and explain a forecast.
- **Lab 4:** the forecast and filing Q&A services in Docker on Minikube with health contracts, the forecast model loaded by alias from an MLflow server in the cluster that mirrors Unity Catalog, promotion without a rebuild, and `make up` to bring everything up (done, change `serve-on-minikube`). Then (change `monitor-drift`, done): a request log, an Evidently drift job every 10 minutes, Prometheus, Alertmanager and Grafana in the cluster, a threshold measured on held-out windows, and an injected drift reaching the on-call engineer in Telegram.
- **Lab 5 (done, change `add-agent`):** a bounded agent (plain Python, native tool calling on Llama 3.3 70B) that calls the filing retriever (`POST /retrieve`, new) and the forecast service as tools, with an allowlist enforced in code, a budget of 6 LLM turns, six stop reasons, a duplicate-call guard, fault injection, a JSON-lines trace per run with tokens and list-price cost, a live CLI (`make agent`, `make agent-demo`, `make agent-trace`), and a 12-task evaluation run twice at temperature 0 and once at the serving temperature (7.2).

### 7.5 Changelog

| Date | Lab | Change and reason |
| --- | --- | --- |
| 2026-10-18 | Lab 1 | First draft. |
| 2026-11-16 | Lab 2 | Marked the document as living: it is revised as each lab clarifies the design. |
| 2026-11-16 | Lab 2 | Platform changed to Databricks Free Edition for the whole system; Docker + Minikube only as a secondary serving copy for learning. Updated 4, 5.3, 5.5, 6.1–6.9, 7.1, 7.4 to match. Reason: one person cannot operate the self-hosted stack; the lecturer confirmed that the pipeline matters, not the specific tools. |
| 2026-11-19 | Lab 2 | Data, pipeline and model sections (5.2–5.4, 6.1, 6.4, 6.5, 7.2) updated to what was built: 12-stock universe, monthly batches, Delta versions as the data version, cleaning rules with row counts, quality gate moved before `load`, price/book dropped, training from 2010, results with the baseline as champion. |
| 2026-11-25 | after Lab 2 | Universe expanded to 100 stocks (5.2); GRU and LSTM challengers (5.3); results of versions 5–8 (7.2). The coverage check of the quality gate now uses each ticker's own trading span, because a long backfill batch flagged a company listed in 2005 (AMP). |
| 2026-12-02 | after Lab 2 | CI now runs lint, a format check and a pytest suite on every push and pull request (workflow `ci`, replacing `lint`), and `main` requires it to pass. Reason: the Lab 2 review noted that CI only ran `ruff check`, so a change could break the labels, the quality gate or the point-in-time join and still be green. The tests use synthetic data, so they need no workspace and no market data. |
| 2026-12-03 | after Lab 2 | Delisted universe members (5.2, 6.9): column `delisted_on`; prices and the quality gate cover only listed members, features keep the history. Reason: AES was taken private on 2026-12-02, Yahoo removed its prices, and the backfill failed with `missing tickers ['AES']`. |
| 2026-12-03 | after Lab 2 | Benchmark changed from `^GSPC` to SPY (5.1, 5.2, 5.3 features, 7.1, 7.2): the labels and `rel_ret_*` now subtract a total return from a total return. Reason: the Lab 2 review found that `^GSPC` has no dividends, so the target was biased; the bias was measured at +0.93 points per 6 months. New `feature_version` `v2`; versions 9–10 retrained; `champion` moved to v9. |
| 2026-12-04 | Lab 3 | LLM component: filing Q&A and forecast explanation over the latest 10-K of the 12 Lab 2 companies (5.1, 5.2). Retrieval, LLM and evaluation (5.3, 5.4), the retrieval and evaluation diagrams (6.1), measured latency, tokens and cost and the API-versus-vLLM choice (6.3, 6.7), rejected alternatives (7.1), results (7.2). Vector Search was replaced by vectors in a Delta table, because the corpus is small and the endpoint would use the shared quota. 10-Qs were dropped from the corpus. |
| 2026-12-07 | after Lab 3 | LLM evaluation revised after the Lab 3 review (5.4, 7.2, new [llm-evaluation.md](llm-evaluation.md)). The judge scores correctness, completeness and relevance and flags unsupported claims and use of the excerpts. Code computes citation validity and hit, refusal and hallucination rates split by retrieval hit and miss, and verbatim copying. The Lab 3 answers were re-judged without new answer calls; a chunk-size sweep (200 / 300 / 500 words) confirmed 300. `hallucinated_source_rate` was replaced by `citation_valid_rate` (code) and `hallucination_rate` (judge). The evaluation-set hash now covers content only (`content-v1`), so the Lab 3 hash `aac3df378cec` and the new `806564f568fe` describe the same 36 questions. Reason: the review found one score too coarse to tell the failure modes apart. |
| 2026-12-07 | Lab 4 | Online serving moved from a planned Databricks Model Serving endpoint to Minikube (6.1, 6.2, 6.3, 6.4, 6.7, 6.8, 7.1, 7.3, 7.4): `ml-service` and `llm-service` with health contracts, an MLflow server in the cluster that mirrors the Unity Catalog alias, images tagged with the commit, `make up`. The request carries the features (6.1). Reason: the endpoint would use the shared Free Edition quota, and Lab 4 grades the services on Minikube. Measured serving latency, memory and cost replace the 6.3 assumptions. |
| 2026-12-07 | Lab 4 | Monitoring on Minikube (5.5, 6.1, 6.6, 6.7, 6.8, 6.9, 7.3, 7.4; change `monitor-drift`). The planned Databricks monitoring job, AI/BI dashboard and SQL e-mail alert were replaced by a request log, a drift CronJob, Prometheus, Alertmanager to Telegram and Grafana in the cluster, because the deployed system has to watch what it serves and the quota is shared. The unjustified first-draft thresholds were replaced by measured ones: `ret_12m` (the champion's only input) > 0.12 on windows of 2,000 rows, 5% false alarms and 99.5% detection of an injected shift. KS p-values were dropped for the Wasserstein distance after the calibration showed KS could not see the shift (5.5% detection). Freshness alerts compare the traffic with the windows, not the job status. The e-mail channel became Telegram. |
| 2026-12-08 | Lab 5 | Agent (change `add-agent`; 5.5, 6.1, 6.7, 6.8, 6.9, 7.1, 7.2, 7.4): a plain-Python loop with native tool calling on Llama 3.3 70B over `POST /retrieve` (new on `llm-service`), `ml-service /predict` and a local `gold.features` snapshot; allowlist in code, a budget of 6 turns, six stop reasons, a duplicate guard, fault injection, JSON-lines traces with list-price cost, a live CLI, and a 12-task evaluation run twice at temperature 0 and once at 0.7. ADK, LangGraph and the OpenAI Agents SDK were rejected because they hide the loop the lab grades. The planned non-indexed ticker XOM was replaced by COP, because XOM is not in the universe. |
