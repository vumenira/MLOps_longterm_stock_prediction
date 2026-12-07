# MLOps long-term stock prediction: 6-month stock excess-return forecasting

[![ci](https://github.com/vumenira/MLOps_longterm_stock_prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/vumenira/MLOps_longterm_stock_prediction/actions/workflows/ci.yml)

Investors who hold stocks for months need to know not only the expected return of a stock but how uncertain it is.
This project builds an ML system that predicts the 10th, 25th, 50th, 75th and 90th percentiles of a stock's 6-month return relative to the S&P 500, from price history and SEC filings. Both sides are total returns: the benchmark is the SPY ETF, whose adjusted close includes dividends like the stocks' (until 2026-12-03 it was the price index `^GSPC`, see [below](#spy-total-return-target-versions-910)).
The predictions are produced for 100 large US stocks (12 in Lab 2, expanded after it) and served to a portfolio analyst, together with the top features behind each forecast.
Because the true return is only known 6 months after each prediction, the system monitors feature drift, interval width and, as labels mature, quantile coverage.
The goal of the course project is not a profitable model but a reproducible, integrated and observed system, built over five labs (design, pipelines, LLM component, serving and monitoring, agent).

Design document: [docs/design.md](docs/design.md)

## Platform

Everything runs on **Databricks Free Edition**, deployed from this repository as a Databricks Asset Bundle ([databricks.yml](databricks.yml), [resources/](resources/)). The pipeline logic is plain Python in [src/](src/); Databricks jobs only call it. Why Databricks instead of the course's local stack: [design.md 6.1, 7.1](docs/design.md).

| Course reference | Here |
| --- | --- |
| DVC + MinIO | Delta table versions (time travel) and a UC Volume for raw files |
| Airflow DAG | Lakeflow job `ingest` |
| MLflow server (PostgreSQL + MinIO) | Managed MLflow + Unity Catalog model registry |

## Reproduce from a clean clone

Prerequisites:
- [uv](https://docs.astral.sh/uv/);
- the [Databricks CLI](https://docs.databricks.com/dev-tools/cli/install.html) (v1.26 or newer);
- a Databricks Free Edition workspace;
- on macOS, `brew install libomp` for LightGBM.

```bash
make setup                                   # Python environment from uv.lock
databricks auth login --host <workspace-url>
# In the workspace SQL editor, once:  CREATE CATALOG stocks;
mkdir -p .databricks/bundle/dev
echo '{"sec_user_agent": "<your name> <your email>"}' > .databricks/bundle/dev/variable-overrides.json

make deploy                                  # schemas, volume, jobs, MLflow experiment
make ingest BATCH_START=2000-01-01 BATCH_END=2026-10-01   # backfill, about 3 minutes
make ingest BATCH_START=2026-10-01 BATCH_END=2026-11-01   # one monthly batch
make train                                   # logs and registers both models
make promote VERSION=<baseline version> REASON="lowest validation pinball loss"
make reproduce VERSION=<version>             # rebuilds a registered version and compares
```

In development mode, the bundle prefixes the schema names with your user, for example `stocks.dev_<user>_silver`.

### Data versioning

The raw data is not committed; Yahoo and SEC terms do not allow redistribution. A clean clone gets it with `make ingest`, which pulls the batch from the sources.

| Layer | Where | What is kept |
| --- | --- | --- |
| Bronze | UC Volume `bronze.raw/<source>/batch_start=<date>/` | Raw Parquet of each batch |
| Silver | Delta `silver.prices`, `silver.fundamentals` | Cleaned, typed rows |
| Gold | Delta `gold.features` | Features, one row per ticker per day, with `feature_version` |

The **data version identifier** is the Delta version of the tables a model was trained on, stored as the tag `data_version` on the MLflow run and the model version. An example is `gold.features@v3;silver.prices@v9`. To read it back:

```sql
SELECT count(*) FROM stocks.dev_<user>_gold.features VERSION AS OF 3;   -- 79,970 rows
```

A re-pull from Yahoo is not byte-identical over time, because Yahoo recomputes `adj_close` after every dividend. That is why models point at Delta versions, not at a re-download. Both tables keep old versions for 365 days.

What arrives (row counts are the checksum the pipeline prints):

| Batch | Universe | Prices | Filings (raw facts) |
| --- | --- | --- | --- |
| 2000-01-01 .. 2026-10-01 (Lab 2) | 12 stocks | 86,276 rows, 13 tickers | 11,244 |
| 2026-10-01 .. 2026-11-01 (Lab 2) | 12 stocks | 286 rows, 13 tickers | 86 |
| 2000-01-01 .. 2026-11-25 (after Lab 2) | 100 stocks | 678,386 rows, 101 tickers | 94,217 |
| 2000-01-01 .. 2026-12-01 (SPY benchmark) | 99 listed stocks + SPY (AES delisted) | 671,921 rows, 100 tickers | 94,261 |

The benchmark SPY is downloaded with the stocks in every price batch and checked by the quality gate like any ticker. The SPY backfill rebuilt the features as `feature_version` `v2` (`gold.features@v8`): 671,918 rows for 100 stocks, AES up to its last trading day in silver (2026-11-24), and no rows for SPY or `^GSPC`. The `v1` rows were left in place (671,621 rows, the same before and after), so models trained on `v1` stay reproducible.

The data is small (about 25 MB for all history of 100 stocks), so it is not sampled by size. The universe is a 100-stock sample of the S&P 500, in [universe.csv](src/mlops_longterm_stock_prediction/data/universe.csv). It has the 12 Lab 2 stocks plus 88 members drawn per sector with seed 42; how they were drawn is in [design.md 5.2](docs/design.md).

## Tests and CI

Every push and pull request runs [.github/workflows/ci.yml](.github/workflows/ci.yml). Each step is a Makefile target, so the same checks run locally before a push:

```bash
make setup          # environment from uv.lock
make lint           # ruff check
make format-check   # ruff format --check
make test           # pytest, about 1 second
```

The tests in [tests/](tests/) cover the platform-independent logic in `src/`:

| Test module | What it pins down |
| --- | --- |
| [test_dataset.py](tests/test_dataset.py) | label = stock minus benchmark forward return; `label_end`; purging at the validation and test starts |
| [test_features_prices.py](tests/test_features_prices.py) | returns, volatility, drawdown, returns relative to the benchmark; the benchmark is not a feature row |
| [test_features_fundamentals.py](tests/test_features_fundamentals.py) | a filing is used from the next trading day, not on its filing date; the 450-day staleness limit |
| [test_quality.py](tests/test_quality.py) | the ×10 corrupted batch fails with the ticker and date; missing, stale and gappy tickers; a ticker listed mid-batch passes |
| [test_transform.py](tests/test_transform.py) | the three fundamentals cleaning rules ([design.md 5.2](docs/design.md)); price deduplication |
| [test_metrics.py](tests/test_metrics.py) | pinball loss on hand-computed values, coverage, interval width |
| [test_baseline.py](tests/test_baseline.py) | quantiles do not cross; a row without `ret_12m` gets the unconditional quantiles |
| [test_rnn.py](tests/test_rnn.py) | GRU / LSTM smoke test; skipped when PyTorch is missing (it is installed only in training jobs, `uv sync --all-groups` locally) |

The tests use small synthetic data built in [tests/conftest.py](tests/conftest.py): prices with a constant daily return, so every expected label, return and drawdown can be computed by hand, and fundamentals with known filing dates. They need no Databricks workspace, no network and no market data, because the raw Yahoo data may not be redistributed and is not in the repository. Spark jobs in [jobs/](jobs/) are not tested in CI.

Changes reach `main` through pull requests. Branch protection on `main` requires the `ci` check to pass before a merge.

## Data pipeline (Lab 2)

One Databricks job, `ingest`, defined in [resources/ingest_job.yml](resources/ingest_job.yml):

```
extract -> validate -> transform -> quality_check -> load -> build_features
```

The batch is the job parameters `batch_start` and `batch_end` (`[start, end)`), never the current time.

### Idempotency

`load` merges a batch into the silver Delta tables on their keys (`MERGE`), and `build_features` rebuilds its `feature_version`. The same interval run twice:

| Run of batch 2026-10-01 .. 2026-11-01 | `silver.prices` | `silver.fundamentals` | `gold.features` |
| --- | --- | --- | --- |
| First | 86,562 | 3,463 | 79,814 |
| Second | 86,562 | 3,463 | 79,814 |

### Quality gate

`quality_check` runs before `load`, so a bad batch never reaches the silver tables. To test it, [scripts/break_batch.sh](scripts/break_batch.sh) multiplies AAPL prices by 10 on 2026-11-10 in the extracted bronze file and reruns the job without `extract`. The gate fails with:

```
QualityGateFailed: prices: daily move > 90% in [AAPL 2026-11-10, AAPL 2026-11-11]
```

`load` and `build_features` are skipped. A normal run of the same batch re-extracts it from the source and passes.

Failed run (the gate is red, downstream tasks are skipped):

![Quality gate failed](docs/img/quality_gate_failed.png)

Successful run:

![Pipeline success](docs/img/pipeline_success.png)

Run history (the red `quality_check` is the broken batch; the two earlier red `load` runs are from development):

![Runs history](docs/img/runs_history.png)

## Models (Lab 2)

Split by time, with purged boundaries ([design.md 5.4](docs/design.md)):
- train 2010–2021;
- validation 2022-01 to 2023-06;
- test 2023-07 to 2026-04.

The metric is the mean pinball loss over the quantiles 0.1, 0.25, 0.5, 0.75 and 0.9; lower is better. Coverage is the share of realized returns below each predicted quantile; ideally it equals the quantile.

| Model | Validation pinball | Test pinball | Test coverage q10 / q50 / q90 |
| --- | --- | --- | --- |
| Rule: 12-month momentum buckets (v3, `champion`) | **0.0510** | **0.0514** | 0.16 / 0.57 / 0.90 |
| LightGBM, one model per quantile (v4) | 0.0528 | 0.0515 | 0.16 / 0.57 / 0.87 |

**The rule beats the model.** Six-month excess returns are close to unpredictable, and 12 stocks with overlapping labels give a small effective sample. Details and the missed q10 coverage target are in [design.md 7.2](docs/design.md).

### After Lab 2: 100 stocks, GRU and LSTM

Four models trained on 100 stocks, registered as versions 5–8:

| Model (version) | Validation pinball | Test pinball | Test coverage q10 / q50 / q90 |
| --- | --- | --- | --- |
| Rule: momentum buckets (v5, `challenger`) | **0.0454** | 0.0580 | 0.20 / 0.57 / 0.88 |
| LightGBM (v6) | 0.0455 | 0.0567 | 0.20 / 0.56 / 0.87 |
| GRU, 60-day sequences (v7) | 0.0456 | **0.0564** | 0.20 / 0.56 / 0.89 |
| LSTM, 60-day sequences (v8) | 0.0458 | 0.0572 | 0.20 / 0.59 / 0.89 |

- Validation picks the rule, so the job put `challenger` on v5. On the test period, the GRU and LightGBM are better, but the test period is not used for selection. `champion` stays on v3 until it is moved by hand.
- All models miss q10 coverage on the test period: the market regime of 2023–2026 is not in the features. Details are in [design.md 7.2](docs/design.md).
- PyTorch (CPU) is installed only in the `train` and `reproduce` jobs. Locally: `uv sync --all-groups`.
- `make reproduce VERSION=7` reproduced the GRU exactly.

### SPY total-return target (versions 9–10)

The Lab 2 review found that the target subtracted a price index without dividends (`^GSPC`) from stock returns with dividends. Measured on 2010–2026, that made every label about **0.93 points too high** per 6 months ([design.md 7.2](docs/design.md)). The benchmark is now SPY, the features are `feature_version` `v2`, and the baseline and LightGBM were retrained:

| Model (version) | Validation pinball | Test pinball | Test coverage q10 / q50 / q90 |
| --- | --- | --- | --- |
| Rule: momentum buckets (v9, `champion`) | **0.0455** | 0.0578 | 0.20 / 0.57 / 0.88 |
| LightGBM (v10) | 0.0456 | **0.0565** | 0.19 / 0.56 / 0.87 |

- This is a different target, so the numbers are not compared with versions 1–8; the tables above stay as history.
- `champion` was moved from v3 to v9 (`make promote VERSION=9 REASON="benchmark changed to SPY total return; new target"`), because the rule is best on validation.
- The GRU and LSTM were not retrained, to save Free Edition quota: **versions 7–8 still predict the old `^GSPC` target.**
- `make reproduce VERSION=9` reproduced the rule exactly.

### Tracking, registry and lineage

- The `train` job ([jobs/train.py](jobs/train.py)) logs each model as a run in the MLflow experiment `stock_quantiles`: parameters, metrics, the config file, the model, and the tags `git_commit`, `data_version` and `benchmark` (the ticker the label subtracts, `SPY` from version 9 on).
- `make train` trains all four model kinds; `make train KINDS=baseline_momentum,lightgbm_quantile` trains only the listed ones, to save quota.
- It registers the models as versions of `stocks.dev_<user>_gold.excess_return_quantiles` in Unity Catalog, with the same tags.
- It puts the alias `challenger` on the version with the best validation score. `make promote` moves `champion` by hand and records the reason as a tag.

![MLflow runs](docs/img/mlflow_runs.png)

![Registered model](docs/img/registered_model.png)

### One command reproduces a registered version

```bash
make reproduce VERSION=3
```

[scripts/reproduce.sh](scripts/reproduce.sh) does the following:
1. Reads `git_commit` from the model version.
2. Checks out that commit in a temporary git worktree and deploys it.
3. Runs the `reproduce` job. It reads the same Delta versions and the logged config, retrains, and compares the test pinball loss with the logged one. The tolerance is a relative 0.1%, which covers float differences between library builds. LightGBM runs deterministic and single-threaded.
4. Redeploys the current code.

```
version 3 (baseline_momentum): original 0.051402, reproduced 0.051402, relative difference 0.00e+00
version 4 (lightgbm_quantile): original 0.051453, reproduced 0.051453, relative difference 0.00e+00
version 9 (baseline_momentum): original 0.057834, reproduced 0.057834, relative difference 0.00e+00
```

## Filing Q&A (Lab 3)

### Corpus and index

`make index` runs the Databricks job `build_index`. It downloads the latest 10-K of the 12 Lab 2 companies from EDGAR, keeping the HTML in `raw/filings_text/` of the bronze Volume. It cuts out Item 1A (Risk Factors) and Item 7 (MD&A), and the quality gate fails the run if a section is missing or under 1,000 words. It then splits the sections into 300-word chunks with 50 words of overlap, embeds them with `all-MiniLM-L6-v2` on CPU, and writes `silver.filing_sections`, `gold.filing_chunks` (365-day retention) and the snapshot `/Volumes/stocks/dev_<user>_gold/rag/chunks.parquet`. All settings are in [rag.yml](src/mlops_longterm_stock_prediction/configs/rag.yml).

```bash
make deploy
make index      # prints: documents: 24, chunks: 1249, index_sha: 2fb4ab0d4038
```

Two runs on 2026-12-04 printed the same counts: 24 documents and 1,249 chunks. The tables were at `@v1`, then `@v2`. Every chunk row carries `index_sha` `2fb4ab0d4038`. The evaluation used these filings:

| Ticker | Accession | Filed | Item 1A words | Item 7 words |
| --- | --- | --- | --- | --- |
| AAPL | 0000320193-26-000026 | 2026-11-03 | 12,332 | 2,712 |
| MSFT | 0001193125-26-323660 | 2026-07-29 | 11,727 | 7,658 |
| NVDA | 0001045810-26-000021 | 2026-02-25 | 17,127 | 5,249 |
| GOOGL | 0001652044-26-000018 | 2026-02-05 | 12,625 | 7,868 |
| AMZN | 0001018724-26-000004 | 2026-02-06 | 8,809 | 6,872 |
| WMT | 0000104169-26-000055 | 2026-03-13 | 13,559 | 8,958 |
| PG | 0000080424-26-000103 | 2026-08-04 | 5,442 | 13,883 |
| KO | 0001628280-26-010047 | 2026-02-20 | 13,502 | 16,669 |
| JPM | 0001628280-26-008131 | 2026-02-13 | 15,516 | 58,550 |
| JNJ | 0000200406-26-000016 | 2026-02-11 | 6,280 | 9,897 |
| UNH | 0000731766-26-000062 | 2026-03-02 | 9,823 | 7,280 |
| CVX | 0000093410-26-000078 | 2026-02-24 | 4,961 | 14,772 |

When a company files a new 10-K, a rebuild picks it up. That changes the counts and the Delta version, and the evaluation runs record which version they used.

### Asking, explaining, evaluating

These commands run on the laptop. They need the `rag` dependency group, which `make` installs on the first call. They call the Databricks Foundation Model APIs with the token of the local Databricks CLI profile and log to the managed MLflow experiment `filing_qa`. They use no Databricks compute: the index snapshot is downloaded through the Files API.

```bash
make ask TICKER=JNJ QUESTION="What does the company say about the outcome of product liability lawsuits?"
make explain TICKER=NVDA             # forecast from eval/forecast_examples.json, run kind explain_demo
make eval MODE=baseline              # 36 questions without retrieval
make eval MODE=retrieval             # hit rate and MRR for top-k 1, 3, 5, 10 (no LLM calls)
make eval MODE=rag                   # answers and judge for top-k 3, 5, 10
make eval MODE=agreement RUN_ID=<rag run id>   # judge versus eval/hand_scores.jsonl
make eval MODE=rejudge RUN_ID=<run id>          # judge the stored answers of a run again (36 judge calls)
make eval MODE=review-sheet RUN_ID=<run id>     # hand-check sheet in .cache/rag/review_sheet.md
make eval MODE=agreement RUN_ID=<run id> HAND_SCORES=eval/hand_scores_dimensions.jsonl
make eval MODE=chunk-sweep CHUNK_WORDS=200,300,500  # retrieval only, re-chunked on the laptop
```

- **Configuration:** [rag.yml](src/mlops_longterm_stock_prediction/configs/rag.yml) holds the corpus, chunking, embedding model, top-k, the endpoint and model names, generation settings and token prices. `index_sha` hashes its `index` section. Retrieval refuses to run on an index built with other settings.
- **Prompts:** [prompts/](src/mlops_longterm_stock_prediction/prompts/), one file per prompt. Every run logs their SHA-256 and attaches the files.
- **Evaluation set:** [eval/filing_qa.jsonl](eval/filing_qa.jsonl), 36 questions (3 per company). They were generated by Qwen3-Next 80B (raw output in [eval/candidates/](eval/candidates/)), then rewritten and checked by hand. A CI test enforces "no company name or ticker, no five words shared with the evidence". `uv run --group rag python -m mlops_longterm_stock_prediction.rag.evalset` checks that every evidence passage is in the current corpus.

Results on 2026-12-04 (all runs: commit `1c6ab43`, `index_sha` `2fb4ab0d4038`, `gold.filing_chunks@v2`, the same evaluation set):

| Run | top-k | Hit rate | MRR | answer_score (judge, 0–1) | Tokens in / out (answers) | Answer p50 / p95 (s) | List price (USD) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `baseline_no_retrieval` | – | – | – | 0.569 | 3,898 / 3,998 | 1.98 / 2.88 | 0.013 |
| `retrieval_only_k1` | 1 | 0.444 | 0.444 | – | – | – | 0 |
| `rag_k3` | 3 | 0.833 | 0.611 | 0.882 | 46,492 / 3,904 | 2.66 / 3.92 | 0.041 |
| `rag_k5` | 5 | 0.861 | 0.618 | 0.938 | 74,325 / 3,809 | 2.14 / 4.00 | 0.059 |
| `rag_k10` | 10 | 0.917 | 0.627 | 0.944 | 144,674 / 3,777 | 2.08 / 14.76 | 0.106 |

The actual cost is 0 USD on Free Edition. The list price uses the pay-per-token rates in `rag.yml` and includes the judge calls. Retrieval lifts the answer score from 0.57 to 0.94, and k = 5 is the default. The judge agrees with 12 hand-scored answers exactly in 0.83 of cases and within ±1 in 0.92; it is lenient on refusals. Analysis: [design.md 7.2](docs/design.md).

**After the Lab 3 review (2026-12-07).** The judge now scores correctness, completeness and relevance and flags unsupported claims and use of the excerpts. Code computes citation, refusal and verbatim checks. The same answers were re-judged, so only the measurement changed. Method, formulas and a worked example: [docs/llm-evaluation.md](docs/llm-evaluation.md).

| Re-judged run | answer_score (Lab 3) | Correctness / completeness / relevance | Hallucination rate | Refusal rate on hit / miss | Citation valid / hit | Verbatim ≥ 12 words |
| --- | --- | --- | --- | --- | --- | --- |
| `baseline_no_retrieval_rejudge` | 0.444 (0.569) | 2.78 / 3.08 / 5.00 | n/a | – / – | – / – | 0.03 |
| `rag_k3_rejudge` | 0.861 (0.882) | 4.44 / 4.50 / 4.94 | 0.028 | 0 / 0.17 | 1.00 / 1.00 | 0.49 |
| `rag_k5_rejudge` | 0.917 (0.938) | 4.67 / 4.64 / 5.00 | 0 | 0 / 0.60 | 1.00 / 1.00 | 0.58 |
| `rag_k10_rejudge` | 0.924 (0.944) | 4.69 / 4.72 / 5.00 | 0 | 0 / 0.33 | 1.00 / 0.97 | 0.51 |

The chunk-size sweep (retrieval only) gives hit rate at 5 of 0.861 / 0.861 / 0.778 and MRR at 5 of 0.548 / 0.618 / 0.557 for 200 / 300 / 500 words, so 300 stays. The 300-word run reproduces the built index exactly. The reference answer never reaches the answering model; a test enforces it. Per-dimension agreement with 13 hand-scored answers is 12 of 13 on every dimension; the one miss is MSFT-3, which the judge passes although it contradicts the reference.

The figures below are drawn from the MLflow API by [scripts/render_filing_qa_figures.py](scripts/render_filing_qa_figures.py) (`uv run python scripts/render_filing_qa_figures.py`), not captured from the UI. In the workspace: **Experiments** → `filing_qa`.

![filing_qa runs](docs/img/filing_qa_runs.png)

![Hit rate and answer score by top-k](docs/img/filing_qa_sweep.png)

![rag_k5 parameters and artifacts](docs/img/filing_qa_run_detail.png)

## Maturity scorecard

| Property | Evidence a reviewer checks | Added in |
| --- | --- | --- |
| Repository reproducible from a clean clone | [CI](https://github.com/vumenira/MLOps_longterm_stock_prediction/actions/workflows/ci.yml) is green: lint, format check and tests of labels, features, the quality gate and metrics; `make setup lint format-check test` succeeds on a fresh clone; `main` accepts only green pull requests | Lab 1 |
| Design document exists and is current | `docs/design.md` follows the template, every section filled or marked as an assumption | Lab 1 |
| Data versioned | `make ingest` pulls the raw data on a clean clone; models point at Delta table versions (`data_version` tag), readable with `VERSION AS OF` | Lab 2 |
| Pipeline idempotent | The same interval run twice gives identical row counts, [above](#idempotency) | Lab 2 |
| Quality gate present | A corrupted batch fails `quality_check` and skips `load`, [screenshot](docs/img/quality_gate_failed.png) | Lab 2 |
| Experiments tracked | Every run in `stock_quantiles` has parameters, metrics, `data_version` and `git_commit`, [screenshot](docs/img/mlflow_runs.png) | Lab 2 |
| Model registered with lineage | UC model version 9 (`champion`) tagged with `data_version`, `git_commit` and `benchmark`; `make reproduce VERSION=9` rebuilds it (version 3, the Lab 2 champion, too) | Lab 2 |
| LLM component evaluated | `make eval MODE=retrieval` and `MODE=rag` log hit rate, MRR, judge correctness / completeness / relevance, hallucination and refusal rates by retrieval hit and miss, and code-computed citation and verbatim metrics on the 36-question [evaluation set](eval/filing_qa.jsonl) to the MLflow experiment `filing_qa`, next to the no-retrieval baseline. `MODE=rejudge` re-measures stored answers, and `MODE=chunk-sweep` compares chunk sizes. Method: [docs/llm-evaluation.md](docs/llm-evaluation.md); [figure](docs/img/filing_qa_runs.png) | Lab 3 |
| Prompts versioned | Prompts are files in [prompts/](src/mlops_longterm_stock_prediction/prompts/); every `filing_qa` run has a `prompt_sha.<name>` parameter and the prompt file as an artifact, [figure](docs/img/filing_qa_run_detail.png) | Lab 3 |
| Cost and latency recorded | Every `filing_qa` run that calls the LLM logs tokens in and out as reported by the API, the actual cost (0 USD) and the list-price cost, and p50 / p95 latency over 36 calls, the first call included | Lab 3 |
