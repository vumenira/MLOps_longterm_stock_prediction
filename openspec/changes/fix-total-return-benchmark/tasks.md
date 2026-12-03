# Tasks

## 1. Target definition in code

- [x] 1.1 Set `BENCHMARK = "SPY"` in `universe.py` (drop the uncommitted `## SPY` comment) and update the example tickers in `ingest/prices.py`; verify `grep -rn "\^GSPC" src jobs scripts` finds no code use
- [x] 1.2 Make `price_features` and `excess_return_labels` output only universe tickers and take the benchmark by name; add tests: a leftover `^GSPC` ticker in the input produces no rows and does not change the other rows; verify `make test` passes
- [x] 1.3 Add a label test with a dividend-paying benchmark (identical stock and benchmark paths give label 0; 10% vs 5% gives 0.05) and a `rel_ret_12m` test against SPY; verify `make test` passes
- [x] 1.4 Set `FEATURE_VERSION = "v2"` in `features/build.py` and `feature_version: v2` in `configs/train.yml`; verify a test asserts the built features carry `v2`

## 2. Lineage and quota controls in the train job

- [x] 2.1 Add the `benchmark` tag to the lineage in `jobs/train.py`, so it lands on the run and on each model version; verify by reading the code path into `register`
- [x] 2.2 Add an optional `--kinds` argument to `jobs/train.py` (comma-separated, default all four) and a `kinds` job parameter in `resources/train_job.yml`; extend `make train` with an optional `KINDS=`; verify `databricks bundle validate` passes
- [x] 2.3 Open a pull request; verify CI is green; merge and `make deploy`

## 3. Data and features on Databricks

- [x] 3.1 Run the backfill `make ingest BATCH_START=2000-01-01 BATCH_END=<first day of the current month>`; verify the quality gate passes and `SELECT min(date), count(*) FROM silver.prices WHERE ticker = 'SPY'` covers the full period
- [x] 3.2 Verify that `gold.features` has `v2` rows with no `SPY` or `^GSPC` ticker, and that the `v1` row count is unchanged; record both counts in the README
- [x] 3.3 Measure the bias: mean and standard deviation of SPY minus `^GSPC` 126-day return over 2010–2026 from `silver.prices`; record the query and the numbers in design.md 7.2

## 4. Retrain and promote

- [x] 4.1 Run `make train KINDS=baseline_momentum,lightgbm_quantile`; verify the new model versions carry the tags `benchmark=SPY`, `data_version` and `git_commit` in Unity Catalog
- [x] 4.2 Move `champion` with `make promote VERSION=<best new version> REASON="benchmark changed to SPY total return; new target"`; verify the alias and the reason tag in the registry
- [x] 4.3 Run `make reproduce VERSION=<new version>`; verify the relative difference is within tolerance
- [x] 4.4 Optional, if quota allows: `make train KINDS=gru_quantile,lstm_quantile`; otherwise state in the README that versions 7–8 use the old target

## 5. Documentation

- [x] 5.1 Update design.md: 5.1 (excess total return over SPY), 5.2 (sources: SPY instead of `^GSPC`), 7.1 (rejected: price index `^GSPC`, `^SP500TR`, equal-weighted universe), 7.2 (new results table and the measured bias), 7.5 changelog; verify no stale `^GSPC` claim remains with `grep -n "GSPC" docs/design.md`
- [x] 5.2 Update the README: the benchmark in the overview and the data section, a new results table for the SPY target (Lab 2 tables kept as history), and which version is `champion`; verify the links and the numbers match the MLflow runs
