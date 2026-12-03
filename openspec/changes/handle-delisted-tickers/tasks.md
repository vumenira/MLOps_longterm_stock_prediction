# Tasks

## 1. Universe and ingestion

- [x] 1.1 Add the `delisted_on` column to `data/universe.csv` (empty for all, `2026-12-02` for AES), parse it as a date in `load_universe()`, and add `listed_tickers()`; verify a test asserts 100 members, AES delisted on 2026-12-02 and 99 listed tickers
- [x] 1.2 Use `listed_tickers()` for the price download in `jobs/extract.py` and for the expected tickers in `jobs/quality_check.py`; keep the filings loop over all members; verify tests: a batch without AES passes `check_prices` with the listed tickers, and a batch missing a listed ticker still fails naming it
- [x] 1.3 Add a test that `build_features` produces rows for a delisted member from its stored prices up to its last date and none after; verify `make test` and `ruff` pass

## 2. Documentation

- [x] 2.1 Update design.md 5.2 (universe: the `delisted_on` column, AES as the first case, the procedure when the gate reports a missing ticker), 6.9 (no delisting return; the last 6 months before delisting have no label) and 7.5 changelog; verify by reading the sections against specs/ticker-universe/spec.md

## 3. Release

- [x] 3.1 Open a pull request; verify CI is green; merge; run `databricks bundle validate` and `make deploy`, and verify the deployed wheel's `universe.csv` contains the AES date

## Workflow follow-up

- Resume `fix-total-return-benchmark` 3.1 (backfill) after deploy.
- Archive this change after review.
