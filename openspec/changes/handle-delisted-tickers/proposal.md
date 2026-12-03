# Proposal

## Why

AES was taken private on 2026-12-02 and delisted from the NYSE. Yahoo then removed its whole price history, so every price extraction now returns no AES rows, for any date range. The quality gate expects every universe ticker in every batch, so the backfill for `fix-total-return-benchmark` fails with `prices: missing tickers ['AES']`. The same will happen to any future universe member that is acquired or delisted. Dropping AES from the universe would make the gate pass, but it would also delete AES from the features for all past years: the training data would then contain only companies that survived to today (survivorship bias).

## What Changes

- `universe.csv` gets a column `delisted_on` (empty for listed companies; `2026-12-02` for AES).
- A delisted ticker stays a member of the universe: its history already in `silver.prices` and `silver.fundamentals` keeps producing feature and label rows up to its last trading day.
- Price extraction does not request delisted tickers, and the quality gate does not expect them in a batch.
- SEC fundamentals are still extracted for delisted tickers, because EDGAR keeps a company's facts after delisting.
- design.md records the rule and AES as its first case.

## Capabilities

### New Capabilities
- `ticker-universe`: which companies the system covers, how a company leaving the market is recorded, and what that means for ingestion, the quality gate and the feature and label tables.

### Modified Capabilities
<!-- none: the continuous-integration spec is not affected -->

## Impact

- Data: `data/universe.csv` (new column).
- Code: `universe.py` (helper for listed tickers), `jobs/extract.py` (prices only for listed tickers), `jobs/quality_check.py` (expected tickers).
- Tests: universe parsing, expected tickers in the gate, features still produced for a delisted ticker from its history.
- No change to `gold.features` versions, the target or the models; the `v2` rebuild in `fix-total-return-benchmark` already includes AES history up to 2026-11-24.
- Docs: design.md 5.2 (universe) and 7.5 changelog.
- Blocks `fix-total-return-benchmark` section 3 (the backfill); that change resumes after this one is deployed.
