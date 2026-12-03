# Proposal

## Why

The Lab 2 review found that the benchmark is not comparable with the stocks. The target is "stock return minus S&P 500 return", but the two sides are measured differently: stocks use Yahoo's `adj_close`, which includes reinvested dividends (total return), while `^GSPC` is a price index whose `adj_close` equals `close` (no dividends). Every label and the features `rel_ret_3m` and `rel_ret_12m` are therefore biased upward by the index's dividend yield, roughly 0.7–1 percentage point per 6 months, and `p_outperform` is overstated. This must be fixed before Lab 3, whose explanation prompt describes these forecasts.

## What Changes

- **BREAKING (target definition):** the benchmark becomes SPY (the S&P 500 ETF). Its `adj_close` is dividend-adjusted by Yahoo in the same way as the stocks, so both sides of the subtraction are total returns. Models trained on the old label are not comparable by pinball loss with the new ones.
- Features and labels are computed only for tickers of the universe, never for the benchmark or any other ticker left in `silver.prices` (the old `^GSPC` rows stay there as history).
- The feature table gets a new `feature_version` (`v2`), because the definition of `rel_ret_*` changes. The `v1` rows stay, so old model versions remain reproducible.
- The price history is re-ingested once (backfill) so that SPY covers 2000 to now, then features are rebuilt and the models retrained.
- To save Free Edition quota, the retrain covers the momentum baseline and LightGBM; the GRU and LSTM are retrained only if quota allows, and the README says which.
- Runs and model versions get a `benchmark` tag, so the label definition is part of the lineage.
- The size of the bias is measured (mean 6-month SPY total return minus `^GSPC` return over 2010–2026) and recorded in design.md.

## Capabilities

### New Capabilities
- `excess-return-target`: what the forecast target is (excess total return over a benchmark), which series serves as the benchmark, which tickers get features and labels, and how the definition is recorded in lineage.

### Modified Capabilities
<!-- none: no specs exist yet -->

## Impact

- Code: `universe.py` (`BENCHMARK`), `features/prices.py` and `model/dataset.py` (filter to the universe), `features/build.py` (`FEATURE_VERSION = "v2"`), `configs/train.yml` (`feature_version: v2`), `model/tracking.py` and `jobs/train.py` (`benchmark` tag), `jobs/train.py` (optional `--kinds` parameter), `resources/train_job.yml`, `ingest/prices.py` (`__main__` example).
- Tests (on top of `add-ci-tests`): the label with a dividend-paying benchmark, no feature or label rows for non-universe tickers.
- Data: one backfill run of `ingest` (about 3 minutes of serverless), one `build_features`, one `train`. New UC model versions; `champion` is moved by hand with the reason "benchmark changed to SPY total return".
- Docs: design.md 5.1, 5.2, 7.1, 7.2, 7.5; README (data, models, a new results table; Lab 2 tables stay as history).
- Depends on `add-ci-tests` being merged first.
