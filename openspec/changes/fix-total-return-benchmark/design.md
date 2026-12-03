# Design

## Context

- `BENCHMARK = "^GSPC"` in `universe.py` is used by `jobs/extract.py` (tickers to download), `jobs/quality_check.py` (expected tickers), `features/prices.py` (`rel_ret_*`) and `model/dataset.py` (labels).
- Both `price_features` and `excess_return_labels` separate the benchmark with `ticker != BENCHMARK`. Every other ticker in the input becomes a forecast row.
- `fetch_prices` calls yfinance with `auto_adjust=False`, so `adj_close` is the dividend- and split-adjusted close. For `^GSPC`, `adj_close == close`.
- `silver.prices` is loaded by `MERGE` on `(ticker, date)`; it keeps every ticker ever loaded. `gold.features` is rebuilt per `feature_version` with `replaceWhere`.
- `make reproduce` checks out the version's commit and reads its Delta versions, so old versions keep their own code and data.
- Free Edition quota is shared with Labs 3–5 and must be spent carefully.

## Goals / Non-Goals

**Goals:**
- A target whose two sides are both total returns.
- Old model versions remain reproducible; new ones are clearly marked as a different target.
- The bias that is being fixed is measured, not only claimed.

**Non-Goals:**
- No change to the horizon, the quantiles, the split or the model code.
- No equal-weighted benchmark (it would change the question, see Decision 1).
- No deletion of the `^GSPC` history from silver.

## Decisions

**1. SPY rather than `^SP500TR` or an equal-weighted universe average.**
- SPY's `adj_close` comes from the same Yahoo adjustment as the stocks, so a dividend is treated identically on both sides of the subtraction. It is also the instrument an investor would actually buy instead of the stock. Its cost is a 0.09% yearly expense ratio (about 0.05 points per 6 months), an order of magnitude smaller than the bias removed. History starts in 1993, before the training start of 2010.
- `^SP500TR` is the official total-return index, but it is computed by S&P with its own reinvestment method, and Yahoo's series for it is less widely used and needs a gap check. Kept as the fallback if SPY data is broken.
- An equal-weighted average of the universe would also remove the mega-cap effect behind the missed q10 coverage (design.md 7.2), but it answers a different question ("better than the average stock", not "better than the index"). It is listed in design.md 7.1 as a rejected alternative.

**2. Filter to the universe explicitly instead of deleting `^GSPC` rows.**
`price_features` and `excess_return_labels` keep only tickers from `load_universe()` for the output, and take the benchmark series by name. Deleting `^GSPC` from silver would also work, but it leaves the code correct only as long as nobody loads an extra ticker again. Keeping `^GSPC` in silver also lets us measure the bias (Decision 5).

**3. A new `feature_version` `v2`.**
The definition of `rel_ret_3m` and `rel_ret_12m` changes, so the rows are a new version of the features. `build_features` writes `v2` with `replaceWhere`, leaving `v1` in place; `train.yml` switches to `v2`. This is the use the `feature_version` column was designed for.

**4. One full backfill run rather than a SPY-only ingestion path.**
`make ingest BATCH_START=2000-01-01 BATCH_END=<first day of the current month>` re-extracts all tickers and SEC facts (about 3 minutes of serverless, as measured on 2026-11-25). The `MERGE` makes it idempotent for the stocks and adds the SPY history. A ticker parameter for the job would save a little quota but add code that is used once.

**5. Measure the bias from silver before retraining.**
One SQL query over `silver.prices`, joining SPY and `^GSPC` by date, gives the mean and the spread of (SPY 126-day return − `^GSPC` 126-day return) over 2010–2026. The number goes into design.md 7.2 as the evidence for this change.

**6. Retrain the baseline and LightGBM only; keep the RNNs optional.**
`jobs/train.py` gets an optional `--kinds` argument (default: all four), and the `train` job a parameter `kinds`. The run for this change uses `baseline_momentum,lightgbm_quantile`. The GRU and LSTM take most of the training time; they are retrained later only if quota allows, and the README says which versions use which target.

**7. `benchmark` tag on runs and model versions.**
Added to the lineage dict in `jobs/train.py`, next to `git_commit` and `data_version`. A reader of the registry can see which target a version predicts without reading the code.

**8. Promotion.**
Pinball loss of the new versions cannot be compared with v3 (`champion`), because the labels differ. The `train` job sets `challenger` as usual among the new versions. `champion` is moved by hand with `make promote` and the reason "benchmark changed to SPY total return; new target".

## Risks / Trade-offs

- [SPY data has gaps or bad adjustments on Yahoo] → The quality gate checks SPY like any ticker (coverage, daily moves). Fallback: `^SP500TR`.
- [The backfill or train run hits the daily Free Edition quota] → Run each step on a separate day if needed; each step is idempotent and can be rerun.
- [Anything else that compares against the benchmark is missed] → Search for `BENCHMARK` and `^GSPC` across the repository (code, docs, scripts) as a task; the new tests fail if `^GSPC` leaks into the features.
- [Results get worse after the fix and look like a regression] → They are a different target. The README presents them in a new table, not as a change of the old numbers.

## Migration Plan

1. Merge `add-ci-tests` first, so the new tests run in CI.
2. Code change and tests on a branch; CI green; merge; `make deploy`.
3. `make ingest` backfill; check that SPY rows cover 2000–now and the quality gate passed.
4. `build_features` (part of the ingest job) writes `v2`; check the row counts.
5. Measure the bias (Decision 5), now that SPY and `^GSPC` are both in silver.
6. `make train` with `kinds=baseline_momentum,lightgbm_quantile`; `make promote`.
7. Rollback: set `train.yml` back to `feature_version: v1` and `BENCHMARK` to `^GSPC`; move `champion` back to v3. No data is lost, because `v1` features and `^GSPC` prices stay.
