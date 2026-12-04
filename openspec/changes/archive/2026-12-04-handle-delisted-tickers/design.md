# Design

## Context

- `load_universe()` reads `data/universe.csv` (`ticker, cik, sector`). It is used for three different purposes: which tickers to download (`jobs/extract.py`), which tickers the gate expects (`jobs/quality_check.py`), and which tickers get features and labels (`features/build.py`, `model/train.py`, after `fix-total-return-benchmark`).
- `check_coverage` fails a batch for a missing expected ticker and for a ticker whose last date is before the batch's last trading day. A ticker absent from the batch is only caught by the first check.
- `silver.prices` is loaded with `MERGE`, so rows already stored are never deleted by later batches. AES has rows from 2000-01-03 to 2026-11-24.
- SEC company facts stay available on EDGAR after a company is delisted; Yahoo price history does not.

## Goals / Non-Goals

**Goals:**
- Ingestion keeps passing the gate after a universe member leaves the market.
- The departed company's history stays in features and labels.
- Adding the next delisting is a one-line edit to `universe.csv`.

**Non-Goals:**
- No delisting return: the cash paid at the take-private ($15 for AES) is not added as a final price. See Risks.
- No automatic detection of delistings; the date is entered by hand when a batch fails.
- No change to `feature_version`, the target or the models.
- No batch scoring change: `gold.predictions` does not exist yet. When it is built, it uses listed tickers only (noted in design.md).

## Decisions

**1. A `delisted_on` column in `universe.csv`, not a separate file or removal.**
The universe stays the one place that says which companies the system covers. A date (rather than a boolean) records when, which the docs and any later scoring need. Removing AES was rejected: `price_features` keeps only universe tickers, so AES would vanish from all past feature rows (survivorship bias).

**2. Two views of the universe: all members and listed members.**
`universe.py` gets `listed_tickers(universe)` returning members with an empty `delisted_on`. Extraction of prices and the gate use it; features, labels, sectors and fundamentals extraction keep using every member. Keeping the filter in one helper prevents the two jobs from disagreeing.

**3. A delisted ticker is never requested, regardless of the batch dates.**
An alternative was "expect it only in batches that end before `delisted_on`". It does not work with Yahoo: once a ticker is delisted, even old date ranges return nothing, so a backfill of 2000–2026 would still fail. Old history comes from silver instead.

**4. Fundamentals are still fetched for delisted members.**
EDGAR keeps the facts, the extraction loop is per CIK, and the gate has no per-ticker check for fundamentals. Skipping them would save about one request; keeping them makes a backfill reproduce the same fundamentals.

## Risks / Trade-offs

- [The last 126 trading days before delisting have no label, because there is no later price] → Those rows are dropped from training like any unlabeled row. The take-private premium is lost from the data; recorded as a limitation in design.md 6.9.
- [A batch with a delisted ticker in Yahoo still returning rows] → Not requested, so it is not loaded; the history in silver is already complete up to the last stored day.
- [Someone forgets to set `delisted_on`] → The gate fails with `missing tickers [...]`, which is the signal to add the date; the procedure goes into design.md.
- [AES silver rows stop on 2026-11-24, a week before the last trading day] → Acceptable: those days have no labels anyway (Risk 1).

## Migration Plan

1. Code, tests and docs on a branch; CI green; merge; `make deploy`.
2. Resume `fix-total-return-benchmark` 3.1: the backfill runs with the new gate.
3. Rollback: clear the AES date; the gate fails again as before. No data changes.
