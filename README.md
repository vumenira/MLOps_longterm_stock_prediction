# MLOps long-term stock prediction: 6-month stock excess-return forecasting

Investors who hold stocks for months need to know not only the expected return of a stock but how uncertain it is.
This project builds an ML system that predicts the 10th, 25th, 50th, 75th and 90th percentiles of a stock's 6-month return relative to the S&P 500, from price history and SEC filings.
The predictions are produced for about 500 large US stocks and served to a portfolio analyst, together with the top features behind each forecast.
Because the true return is only known 6 months after each prediction, the system monitors feature drift, interval width and, as labels mature, quantile coverage.
The goal of the course project is not a profitable model but a reproducible, integrated and observed system, built over five labs (design, pipelines, LLM component, serving and monitoring, agent).

Design document: [docs/design.md](docs/design.md)

## Quick start

```
make setup   # install the pinned environment (uv)
make lint    # run ruff
```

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

## Maturity scorecard

| Property | Evidence a reviewer checks | Added in |
| --- | --- | --- |
| Repository reproducible from a clean clone | CI is green; `make setup` and `make lint` succeed on a fresh clone | Lab 1 |
| Design document exists and is current | `docs/design.md` follows the template, every section filled or marked as an assumption | Lab 1 |
