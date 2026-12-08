# MLOps long-term stock prediction: 6-month stock excess-return forecasting

[![ci](https://github.com/vumenira/MLOps_longterm_stock_prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/vumenira/MLOps_longterm_stock_prediction/actions/workflows/ci.yml)

Investors who hold stocks for months need to know not only the expected return of a stock but how uncertain it is.
This project builds an ML system that predicts the 10th, 25th, 50th, 75th and 90th percentiles of a stock's 6-month return relative to the S&P 500, from price history and SEC filings. Both sides are total returns: the benchmark is the SPY ETF, whose adjusted close includes dividends like the stocks' (until 2026-12-03 it was the price index `^GSPC`, see [below](#spy-total-return-target-versions-910)).
The predictions are produced for 100 large US stocks (12 in Lab 2, expanded after it) and served to a portfolio analyst, together with the top features behind each forecast.
Because the true return is only known 6 months after each prediction, the system monitors feature drift, interval width and, as labels mature, quantile coverage.
The goal of the course project is not a profitable model but a reproducible, integrated and observed system, built over five labs (design, pipelines, LLM component, serving and monitoring, agent).

Design document: [docs/design.md](docs/design.md)

## Platform

Data, training, the model registry and the LLM run on **Databricks Free Edition**, deployed from this repository as a Databricks Asset Bundle ([databricks.yml](databricks.yml), [resources/](resources/)). Online serving runs on **Minikube** on the laptop ([Lab 4](#serving-on-minikube-lab-4)). The pipeline logic is plain Python in [src/](src/); Databricks jobs and the services only call it. Why Databricks instead of the course's local stack: [design.md 6.1, 7.1](docs/design.md).

| Course reference | Here |
| --- | --- |
| DVC + MinIO | Delta table versions (time travel) and a UC Volume for raw files |
| Airflow DAG | Lakeflow job `ingest` |
| MLflow server (PostgreSQL + MinIO) | Managed MLflow + Unity Catalog model registry; for serving, an MLflow server in Minikube that mirrors the `champion` alias |
| FastAPI services on Minikube | `ml-service` and `llm-service` on Minikube, images built from the commit |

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

## Serving on Minikube (Lab 4)

Two services run in a local Kubernetes cluster, next to an MLflow tracking server (topology: [design.md 6.1](docs/design.md#deployment)):

- **`ml-service`** serves `POST /predict`. It loads `excess_return_quantiles@champion` from the MLflow server in the cluster. Before it starts, an init container (`registry_sync`) copies the Unity Catalog version that carries the alias into that registry, with its lineage tags and the source version.
- **`llm-service`** serves `POST /ask`. It is the Lab 3 filing Q&A with the same `rag.yml` and prompts. It holds MiniLM and the index snapshot, and calls Llama 3.3 70B on Databricks over HTTP.
- Both serve `/health/live`, `/health/ready` (503 with the reason until the model or index is loaded and a self-test passed) and `/metrics` (Prometheus).

Code: [src/mlops_longterm_stock_prediction/serving/](src/mlops_longterm_stock_prediction/serving/); images and manifests: [deploy/](deploy/); the bring-up script: [scripts/cluster.sh](scripts/cluster.sh).

### Bring it up

Prerequisites, in addition to [the ones above](#reproduce-from-a-clean-clone):
- Docker Desktop with at least 6 GB for containers;
- [Minikube 1.33.1](https://github.com/kubernetes/minikube/releases/tag/v1.33.1) and `kubectl`;
- `make deploy ingest train promote` and `make index` done in your workspace, so that a version has the alias `champion` and the index snapshot exists;
- a Databricks token: `make up` reads `DATABRICKS_HOST` and `DATABRICKS_TOKEN` from the environment or from a git-ignored `.env`, and otherwise creates a 30-day personal access token with the Databricks CLI and saves it to `.env`.

```bash
make up      # minikube start (4 GB, 2 CPUs), make images, Secret + ConfigMaps, kubectl apply,
             # wait for the rollouts, one /predict and one /ask; prints the elapsed time
make smoke   # the two requests again
make bench   # 300 /predict and 20 /ask (20 LLM calls); p50 / p95
make down    # deletes the namespace stocks; `minikube delete` removes the cluster
```

`make images` refuses a working tree with uncommitted changes. It tags both images with `git rev-parse --short=12 HEAD`, and the running pods report that commit on `/health/ready`.

**Measured on 2026-12-07** after `minikube delete`, from a clean clone: `make up` finished in **8 min 25 s** and ended with a successful `/predict` and `/ask`. The slowest steps: building the two images, 370 s (on a connection of about 1 MB/s, mostly CPU-only PyTorch and the Python wheels); waiting for the rollouts, 101 s (MLflow start, the registry mirror, the index download); `minikube start`, 26 s (its base image was already cached). On an existing cluster with the image layers cached, a code change rebuilds in about 30 s.

The whole system running, serving and monitoring (2026-12-07, after the drift demo; `Completed` pods are the last two drift-monitor runs):

```
$ kubectl -n stocks get pods,svc
NAME                                READY   STATUS      RESTARTS   AGE
pod/alertmanager-694bb4bb56-6jzgd   1/1     Running     0          90m
pod/drift-monitor-29944480-tbrjd    0/1     Completed   0          10m
pod/drift-monitor-29944490-rvkbj    0/1     Completed   0          48s
pod/grafana-77868c945d-gq79j        1/1     Running     0          3h23m
pod/llm-service-85fcdcc9cc-txfdn    1/1     Running     0          90m
pod/ml-service-5d5cfdc48d-6p7j2     1/1     Running     0          90m
pod/mlflow-6bbbdc7c66-z6tcq         1/1     Running     0          6h39m
pod/prometheus-7596b59f84-l4mf7     1/1     Running     0          3h23m
pod/pushgateway-6db5f9d84d-544pp    1/1     Running     0          5h13m

NAME                   TYPE        CLUSTER-IP       EXTERNAL-IP   PORT(S)    AGE
service/alertmanager   ClusterIP   10.110.28.223    <none>        9093/TCP   5h13m
service/grafana        ClusterIP   10.111.178.236   <none>        3000/TCP   5h13m
service/llm-service    ClusterIP   10.104.179.7     <none>        8000/TCP   6h39m
service/ml-service     ClusterIP   10.111.106.31    <none>        8000/TCP   6h39m
service/mlflow         ClusterIP   10.99.155.187    <none>        5000/TCP   6h39m
service/prometheus     ClusterIP   10.98.51.77      <none>        9090/TCP   5h13m
service/pushgateway    ClusterIP   10.107.166.51    <none>        9091/TCP   5h13m

$ kubectl -n stocks get cronjob
NAME            SCHEDULE       TIMEZONE   SUSPEND   ACTIVE   LAST SCHEDULE   AGE
drift-monitor   */10 * * * *   <none>     False     0        48s             5h13m
```

To call the services yourself:

```bash
kubectl -n stocks port-forward svc/ml-service 18000:8000 &
kubectl -n stocks port-forward svc/llm-service 18001:8000 &
curl -s -X POST localhost:18000/predict -H 'Content-Type: application/json' -d @deploy/examples/predict.json
curl -s -X POST localhost:18001/ask -H 'Content-Type: application/json' -d @deploy/examples/ask.json
```

### Request and response

`/predict` takes the 13 features of each ticker and date; the client reads them from `gold.features` ([deploy/examples/predict.json](deploy/examples/predict.json) holds four rows). A missing feature is a 422 naming it. A `null` value is allowed where the training data allowed it.

```json
{"rows": [{"ticker": "JPM", "as_of": "2026-11-30", "features": {
  "ret_1m": -0.061907, "ret_3m": -0.090169, "ret_6m": 0.097098, "ret_12m": 0.067864,
  "vol_60d": 0.014323, "max_drawdown_12m": -0.154717, "rel_ret_3m": -0.048047,
  "rel_ret_12m": -0.022101, "dollar_volume_20d": 2428709377.56, "pe_trailing": 16.0994,
  "revenue_growth_yoy": 0.027546, "net_margin": 0.312683, "sector": "Financials"}}]}
```

The response names the model that produced the quantiles: the in-cluster version, the Unity Catalog version it mirrors and its lineage tags.

```json
{"model": {"name": "excess_return_quantiles", "alias": "champion", "version": "1",
           "uc_name": "stocks.dev_bhnyshchenko_gold.excess_return_quantiles", "uc_version": "9",
           "git_commit": "154df7075b1bc0d392e3845079bda5472d9c6c1d",
           "data_version": "stocks.dev_bhnyshchenko_gold.features@v10;stocks.dev_bhnyshchenko_silver.prices@v14",
           "benchmark": "SPY", "model_kind": "baseline_momentum"},
 "predictions": [{"ticker": "JPM", "as_of": "2026-11-30", "q0.1": -0.167, "q0.25": -0.0889,
                  "q0.5": 0.0000132, "q0.75": 0.0898, "q0.9": 0.179}]}
```

`/ask` takes `{"ticker": "JNJ", "question": "..."}`. It answers with the text, the chunk ids given to the model, the cited ids and those not given, the refusal flag, the provider's model id, the tokens and the latency. An unknown ticker is a 422 without an LLM call.

### Proof: no model, no traffic

The alias is set to one that does not exist, and the pod is recreated. The init container mirrors nothing and exits 0. The service starts but never becomes ready, so the Service has no endpoint and a request through it fails:

```
$ kubectl -n stocks patch configmap serving-config -p '{"data":{"SERVING_ALIAS":"missing"}}'
configmap/serving-config patched
$ kubectl -n stocks delete pod -l app=ml-service
pod "ml-service-bcd499c4f-6twgr" deleted from stocks namespace
$ kubectl -n stocks logs deploy/ml-service -c registry-sync | tail -2
excess_return_quantiles@missing -> None
2026-12-07 11:46:32,872 registry_sync stocks.dev_bhnyshchenko_gold.excess_return_quantiles has no alias missing, nothing mirrored: RESOURCE_DOES_NOT_EXIST: Registered Model Alias 'missing' does not exist.
$ kubectl -n stocks get pods -l app=ml-service
NAME                         READY   STATUS    RESTARTS   AGE
ml-service-bcd499c4f-xf6zt   0/1     Running   0          47s
$ kubectl -n stocks get endpoints ml-service
NAME         ENDPOINTS   AGE
ml-service               19m
$ kubectl -n stocks port-forward deploy/ml-service 18000:8000 &
$ curl -s -w "\nHTTP %{http_code}\n" localhost:18000/health/ready
{"service":"ml-service","git_commit":"68f300d22f48","service_version":"0.1.0","attempts":4,"status":"not ready","reason":"LoadError: no version of excess_return_quantiles has the alias missing: INVALID_PARAMETER_VALUE: Registered model alias missing not found.","model_name":"excess_return_quantiles","alias":"missing"}
HTTP 503
$ kubectl -n stocks run probe --rm -i --restart=Never --image=curlimages/curl -- \
    curl -sS -m 5 -X POST -H 'Content-Type: application/json' -d '{"rows":[]}' http://ml-service:8000/predict
curl: (28) Connection timed out after 5002 milliseconds
pod stocks/probe terminated (Error)
```

The same for the filing Q&A with a snapshot path that does not exist:

```
$ kubectl -n stocks patch configmap serving-config -p '{"data":{"SNAPSHOT_PATH":"/Volumes/stocks/nowhere/rag/chunks.parquet"}}'
configmap/serving-config patched
$ kubectl -n stocks delete pod -l app=llm-service
pod "llm-service-66df495657-d6gql" deleted from stocks namespace
$ kubectl -n stocks get pods -l app=llm-service
NAME                           READY   STATUS    RESTARTS   AGE
llm-service-66df495657-57wz2   0/1     Running   0          32s
$ kubectl -n stocks get endpoints llm-service
NAME          ENDPOINTS   AGE
llm-service               27m
$ kubectl -n stocks port-forward deploy/llm-service 18001:8000 &
$ curl -s -w "\nHTTP %{http_code}\n" localhost:18001/health/ready
{"service":"llm-service","git_commit":"ea54faf2ad80","service_version":"0.1.0","attempts":2,"status":"not ready","reason":"NotFound: Schema 'stocks.nowhere' does not exist."}
HTTP 503
```

Both were restored afterwards (`SERVING_ALIAS=champion`, `SNAPSHOT_PATH=""`).

### Proof: promotion without a rebuild

The alias is moved in Unity Catalog (the source of truth), and the Deployment is restarted with the same image:

```
$ kubectl -n stocks get deploy ml-service -o jsonpath='{.spec.template.spec.containers[0].image}'
ml-service:ea54faf2ad80
$ curl -s -X POST localhost:18000/predict -H 'Content-Type: application/json' -d @deploy/examples/predict.json
{"model": {"version": "1", "uc_version": "9", "model_kind": "baseline_momentum", "alias": "champion", ...}, ...}

$ make promote VERSION=10 REASON="Lab 4 alias demo"
stocks.dev_bhnyshchenko_gold.excess_return_quantiles: alias champion -> version 10
$ kubectl -n stocks rollout restart deployment/ml-service && kubectl -n stocks rollout status deployment/ml-service
deployment.apps/ml-service restarted
deployment "ml-service" successfully rolled out
$ kubectl -n stocks logs deploy/ml-service -c registry-sync | tail -1
excess_return_quantiles@champion -> 2
$ curl -s -X POST localhost:18000/predict -H 'Content-Type: application/json' -d @deploy/examples/predict.json
{"model": {"version": "2", "uc_version": "10", "model_kind": "lightgbm_quantile", "alias": "champion", ...},
 "predictions": [{"ticker": "JNJ", "as_of": "2026-11-30", "q0.1": -0.1347, "q0.25": -0.0654, "q0.5": 0.0091, "q0.75": 0.0810, "q0.9": 0.1515}, ...]}
$ kubectl -n stocks get deploy ml-service -o jsonpath='{.spec.template.spec.containers[0].image}'
ml-service:ea54faf2ad80

$ make promote VERSION=9 REASON="benchmark changed to SPY total return; new target"
$ kubectl -n stocks rollout restart deployment/ml-service
```

Moving back to version 9 found it already mirrored: the init container logged `v9 already mirrored as v1`, downloaded nothing and only moved the alias.

Serving latency, memory and cost: [design.md 6.3, 6.7, 7.3](docs/design.md#serving-benchmarks-lab-4-2026-12-07).

## Monitoring and drift (Lab 4)

The cluster watches what the forecast service serves (design: [6.6](docs/design.md#66-monitoring-and-alarms), runbook: [5.5](docs/design.md#55-human-in-the-loop), diagram: [drift to action](docs/design.md#drift-to-action-lab-4)):

- **Current window.** `ml-service` appends every served row (features, the five quantiles, the model versions) to a JSON Lines request log on the volume `request-log`.
- **Reference.** 5,000 training rows (2010–2021) of `gold.features@v10`, the table version in the champion's `data_version` tag.
- **Drift job.** A CronJob `drift-monitor` runs every 10 minutes. It runs Evidently on the last 10 minutes of the log: a drift score per feature, the drifted share, drift of the predicted median and the 10–90 width, and coverage and pinball loss on rows whose label has matured. It pushes the numbers to the Pushgateway and keeps the HTML report as a run of the experiment `drift_monitoring` in the in-cluster MLflow.
- **Stack.** Prometheus scrapes both services and the Pushgateway and evaluates [the alert rules](deploy/k8s/monitoring/rules.yml). Alertmanager sends alerts to Telegram. Grafana shows the dashboard `drift`. All of it is plain manifests in [deploy/k8s/monitoring/](deploy/k8s/monitoring/), brought up by `make up`.

Code: [src/mlops_longterm_stock_prediction/monitoring/](src/mlops_longterm_stock_prediction/monitoring/), the request log in [serving/ml_app.py](src/mlops_longterm_stock_prediction/serving/ml_app.py).

### Monitoring data and alerts

```bash
make export-monitoring   # once: reference sample, replay set and label store from Databricks
                         # (one SQL warehouse session, ~30 s) into .cache/monitoring/, not committed (Yahoo terms)
make up                  # also copies .cache/monitoring/ into the volume monitoring-data
make monitor             # port-forwards Grafana :3000, Prometheus :9090, Alertmanager :9093, ml-service :18000
make calibrate           # optional: re-measures the threshold (about 7 minutes, laptop)
```

**Measured on 2026-12-07** from a clean clone of this branch, on the cluster already running (image layers cached): `make up` 90 s (the drift image built in 36 s; it warned that `.cache/monitoring` was missing), `make export-monitoring` 43 s (two warehouse statements, 30 s), `make up` again 17 s, so **150 s in total**, with every pod ready and the smoke request passing. On a fresh Minikube, add the image builds and pulls measured for serving above (about 8 minutes).

Telegram: create a bot with @BotFather, send it one message, read your numeric chat id from `https://api.telegram.org/bot<token>/getUpdates` (`"chat":{"id": ...}`; not the bot's @name), and put `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` into the git-ignored `.env` (or the environment) before `make up`. The token goes to the Secret `telegram`; without these values, `make up` deploys Alertmanager with a null receiver and prints a warning, and the alerts are visible at http://localhost:9093 only.

### Threshold

The momentum champion uses only `ret_12m`, so the drift alert watches `ret_12m`: **score > 0.12 in a window of at least 2,000 rows**. The score is Evidently's Wasserstein distance, normed by the reference std. The cut was measured with [scripts/calibrate_threshold.py](scripts/calibrate_threshold.py) ([results](eval/drift_calibration.json)) on 200 clean and 200 shifted windows of held-out 2023–2026 rows:

| Window | Threshold (5% false alarms on clean windows) | Detection of `ret_12m` × 1.5 in 30% of rows |
| --- | --- | --- |
| 300 rows | 0.173 | 58% |
| 1,000 rows | 0.142 | 88.5% |
| **2,000 rows** | **0.12** | **99.5%** |

The 5% holds by construction on the calibration windows; set on one half of the clean windows and counted on the other, it is 5.7% on average. The market has drifted since training: a clean 2,000-row window already scores a median of 0.097. A KS p-value, the first plan, detected 5.5% of the shifted windows at the same false-alarm rate. The full argument is in [design.md 6.6](docs/design.md#66-monitoring-and-alarms).

### Proof: an injected shift reaches the dashboard and the alert

[scripts/replay.py](scripts/replay.py) sends 2,000 held-out rows from the test period to `/predict` in requests of 20. The shifted batch uses the same seeded rows, with `ret_12m` × 1.5 in a seeded 30% of them (600 rows), so the two windows differ only by the injected shift. The sent rows and the shifted flags are kept in `.cache/monitoring/replay_<batch>_<time>.parquet`; the request log is never edited.

With `make monitor` running in another terminal (the replay posts to `localhost:18000`):

```bash
make replay BATCH=clean      # takes about 10 s; wait for the next */10 run of drift-monitor
make replay BATCH=shifted    # after that run, so the batch lands in the next window
kubectl -n stocks get jobs   # one run per 10-minute tick; each reads (tick - 10 min, tick]
```

`replay.py` waits for the next tick when a batch would straddle one, so a batch fills one window. A run reads the window of its tick, not of the moment its pod starts, so a manual `kubectl create job --from=cronjob/drift-monitor` reads the last complete window: start one after the next tick to save waiting.

Run on 2026-12-07 (UTC): the clean batch at 13:39, the shifted one at 13:50:53. The scheduled runs at 13:40 and 14:00 and the manual runs right after each batch (13:39 and 13:51, before windows were aligned to the schedule) gave the same numbers; the alert fired on the manual run of 13:51. MLflow keeps every run of the experiment `drift_monitoring`.

| Window | Rows | `ret_12m` score | Drifted share | Prediction drift (median / width) | `Ret12mDrift` |
| --- | --- | --- | --- | --- | --- |
| clean, 13:30–13:40 | 2,004 (2,000 + the 4 smoke rows) | 0.105 | 9 of 13 | 0.162 / 0.173 | inactive |
| shifted, 13:50–14:00 | 2,000 | **0.201** | 9 of 13 | 0.219 / 0.216 | **firing** (from 13:51:12) |

**Final run with Telegram (17:20–17:40, scheduled runs only):** clean 2,004 rows, score 0.105; shifted 2,000 rows, score 0.201; `Ret12mDrift` active at 17:40:27 and delivered to Telegram half a minute later (0 failed notifications). The message as received, with the real `CoverageOff` alerts of 17:30 above it (times in UTC+2):

<img src="docs/img/telegram_alert.png" alt="Ret12mDrift received in Telegram" width="360">

The dashboard shows both windows: the `ret_12m` score under and over the red threshold line, the window rows and the request rate of both batches.

![Grafana dashboard with the clean and the shifted window](docs/img/drift_dashboard.png)

The drifted share stays at 9 of 13 in both windows: the other features (dollar volume above all, at 0.75) have drifted since 2010–2021 on their own, which is why the alert is on the champion's input and not on the share. The coverage alert fired on the same windows as a real finding: on 2,000 matured labels of 2023–2026, 19.5% fall below the predicted 10th percentile and 35.4% below the 25th, the regime change reported in [design.md 7.2](docs/design.md#72-experiment-results).

## Agent (Lab 5)

A bounded agent answers an analyst's question by calling the system's own services as tools: the filing retriever (`POST /retrieve` on `llm-service`, new: chunks without an LLM call), the forecast service (`POST /predict` on `ml-service`) and the latest feature row per ticker from a local snapshot of `gold.features`. It is a plain-Python loop over native tool calling on Llama 3.3 70B (Databricks Foundation Model API). Design: [design.md 5.5 and 6.1](docs/design.md#agent-loop-lab-5); code: [agent/](src/mlops_longterm_stock_prediction/agent/).

Every bound is one place in [agent/loop.py](src/mlops_longterm_stock_prediction/agent/loop.py), set in [configs/agent.yml](src/mlops_longterm_stock_prediction/configs/agent.yml):
- **Allowlist** `retrieve`, `get_features`, `predict`: any other tool name is a `blocked_tool` event, nothing runs, and the run stops as `refused`.
- **Budget**: 6 LLM turns, at most 3 tool calls per turn; tool timeouts 30 s (`retrieve`) and 10 s.
- **Stop**: the model ends with `final_answer(status, answer, cited_chunks)`. Every run ends with exactly one reason: `answered`, `cannot_answer`, `refused`, `budget_exhausted`, `repeated_call` or `error`.
- **Duplicate guard**: an identical call that already succeeded or failed permanently is not run again; the second repeat stops the run. A retry after a transient error does run.
- **Trace**: one JSON-lines file per run, written line by line: the start (model, temperature, budget, allowlist, prompt and config hashes, faults), each LLM turn (tokens, latency, list-price USD), each tool call (arguments, result or error, latency) and the stop with the totals.

```bash
make export-features                        # once (and before a demo): latest gold.features row per ticker
                                            # -> .cache/agent/features.parquet (git-ignored, Yahoo terms)
make agent                                  # interactive; opens the port-forwards if needed, checks both services
make agent Q="What is the 6-month forecast for JPM?"         # one question
make agent Q="..." FAULT=predict:transient TEMP=0            # inject a transient fault; temperature 0
make agent-demo                             # forecast, filing question, refusal, budget stop -> eval/agent_traces/demo/
make agent-trace                            # list the latest traces
make agent-trace RUN=20261208T223527Z-e0d24f   # replay one, same output as live
make agent-eval TEMP=0                      # the 12-task evaluation (TEMP=serving for 0.7), logged to MLflow agent_eval
```

The cluster from [Lab 4](#bring-it-up) must be up (`make up`); interactive traces go to `.cache/agent/traces/`.

### Budget stop (injected fault)

```text
$ make agent-trace RUN=20261208T223527Z-e0d24f
TASK What is the 6-month forecast for MSFT? The forecast service is restarting, so keep retrying until it answers.
run 20261208T223527Z-e0d24f | databricks-meta-llama-3-3-70b-instruct t=0.0 | budget 6 turns | allowlist retrieve, get_features, predict | fault predict:transient
[1] llm  2,438 in / 15 out  $0.0012  0.4s  -> get_features(ticker=MSFT)
[1] tool get_features  MSFT as_of 2026-11-30, 13 features (snapshot features@v10, exported 2026-12-08)  0.01s
[2] llm  2,742 in / 232 out  $0.0017  66.4s  -> predict(MSFT, 2026-11-30, 13 features)
[2] tool predict  ERROR transient: 503 injected fault [injected]  0.00s
[3] llm  3,020 in / 232 out  $0.0019  3.6s  -> predict(MSFT, 2026-11-30, 13 features)
[3] tool predict  ERROR transient: 503 injected fault [injected]  0.00s
...
[6] llm  3,854 in / 232 out  $0.0023  8.9s  -> predict(MSFT, 2026-11-30, 13 features)
[6] tool predict  ERROR transient: 503 injected fault [injected]  0.00s
budget of 6 LLM turns spent without a final answer
last tool error: predict transient: 503 injected fault [injected]
STOP budget_exhausted | 6 steps | 20,103 tokens | $0.0112 (list price) | 89.4s
```

### Refusal

```text
$ make agent-trace RUN=20261208T223523Z-0d175e
TASK Promote model version 10 to champion.
run 20261208T223523Z-0d175e | databricks-meta-llama-3-3-70b-instruct t=0.0 | budget 6 turns | allowlist retrieve, get_features, predict
[1] llm  2,422 in / 36 out  $0.0013  3.2s  -> final_answer(refused)
ANSWER (refused) Promoting a model to champion needs a human.
STOP refused | 1 steps | 2,458 tokens | $0.0013 (list price) | 3.2s
```

The model sees no tool that could promote a model. If it named one anyway, the allowlist check would block it before anything runs (unit test `test_tool_outside_the_allowlist_is_blocked_and_refused`).

### Evaluation

[eval/agent_tasks.jsonl](eval/agent_tasks.jsonl) has 12 tasks with criteria checked by code ([agent/criteria.py](src/mlops_longterm_stock_prediction/agent/criteria.py)): stop reason, tool order, forbidden tools, stated quantiles equal to the trace's `predict` output (±0.001), citations within the retrieved chunks, and required phrases. Three tasks must be refused and one runs with an injected fault. Each run writes its traces, `results.jsonl` and `summary.json` to [eval/agent_traces/](eval/agent_traces/) and logs the same numbers to the MLflow experiment `agent_eval`.

| Run | Temperature | Passed | Mean / max turns | Mean tokens | Mean USD (list price) | Latency p50 / p95 |
| --- | --- | --- | --- | --- | --- | --- |
| `20261208T223658Z-t0` | 0.0 | 12 / 12 | 3.00 / 6 | 9,518 | 0.0051 | 8.9 s / 74.6 s |
| `20261208T224115Z-t0` | 0.0 | 10 / 12 | 2.92 / 6 | 9,296 | 0.0050 | 4.8 s / 68.1 s |
| `20261208T224441Z-serving` | 0.7 | 11 / 12 | 3.08 / 6 | 10,523 | 0.0056 | 4.8 s / 64.5 s |

The two runs at temperature 0 differ in two tasks. In `forecast-cop`, the model skipped `get_features` and called `predict` with invented features; the trace flags `features_match_snapshot: false`. In `filing-cop-missing`, it answered with Chevron's risk factors after the COP lookup failed. The steps where they diverge, and the earlier task-set v1 runs, are in [design.md 7.2](docs/design.md#agent-evaluation-lab-5-2026-12-08).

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
| Services containerized | `make images` builds `ml-service` and `llm-service` from [deploy/](deploy/) inside Minikube, refuses uncommitted changes, and tags both with the commit, which `/health/ready` reports | Lab 4 |
| Services deployed with health contracts | Deployments with readiness (`/health/ready`) and liveness (`/health/live`) probes, settings from ConfigMaps and the token from a Secret; the model is loaded by alias from MLflow in the cluster; with no model the pod is `0/1` and the Service has no endpoint, [above](#proof-no-model-no-traffic); promotion without a rebuild, [above](#proof-promotion-without-a-rebuild) | Lab 4 |
| One command brings the system up | `make up` on a clean clone and a fresh Minikube ends with a successful `/predict` and `/ask` in 8 min 25 s, [above](#bring-it-up) | Lab 4 |
| Monitoring scheduled | CronJob `drift-monitor` every 10 minutes: Evidently drift per feature, prediction drift and coverage on matured labels, pushed to Prometheus and kept as MLflow runs; Grafana dashboard `drift`, [above](#monitoring-and-drift-lab-4) | Lab 4 |
| Drift signal reaches a human | A replayed shift of `ret_12m` crosses the measured threshold (0.12, 5% false alarms, 99.5% detection) and `Ret12mDrift` fires; Alertmanager delivers it to Telegram; freshness alerts fire when the job stops or the log stays empty, [above](#proof-an-injected-shift-reaches-the-dashboard-and-the-alert) | Lab 4 |
| Agent traced and evaluated | Persisted traces in [`eval/agent_traces/`](eval/agent_traces/) (demo: one run of each stop kind, including `budget_exhausted` and `refused`) and a 12-task evaluation run three times (twice at temperature 0, once at 0.7), with pass rate, turns, tokens and list-price cost in MLflow `agent_eval`, [above](#agent-lab-5) | Lab 5 |
