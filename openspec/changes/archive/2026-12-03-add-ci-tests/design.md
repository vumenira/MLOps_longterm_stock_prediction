# Design

## Context

- `.github/workflows/lint.yml` runs `make setup` and `make lint` (`ruff check`) on every push and pull request. All runs are green; there are no tests.
- The business logic is plain pandas in `src/mlops_longterm_stock_prediction/`. Databricks-specific code (Spark, Delta, MLflow registry) lives only in `jobs/*.py`. This split makes the logic testable without the platform.
- `data_sample/*.parquet` exists locally but is git-ignored (Yahoo terms forbid redistribution), so CI cannot read it.
- PyTorch is in the `rnn` dependency group and is not installed by `make setup` (`uv sync`).
- The repository is public, so GitHub branch protection is available on the free plan.
- `ruff format --check` currently flags one file: the uncommitted edit in `universe.py`.

## Goals / Non-Goals

**Goals:**
- Fast CI (under about 2 minutes) that fails on a broken label, feature, gate or metric.
- One way to run the checks: the same Makefile targets locally and in CI.
- Tests that a reader can use as executable documentation of the non-obvious rules (purging, point in time, the quality gate thresholds).

**Non-Goals:**
- No tests of `jobs/*.py`, Spark or Delta writes: they need a workspace, and running them in CI would spend Free Edition quota.
- No deployment from CI (`databricks bundle deploy` stays manual).
- No coverage percentage target.
- No tests of the PyTorch models in CI.

## Decisions

**1. pytest with synthetic fixtures, not the sample parquet.**
Fixtures in `tests/conftest.py` build a few tickers plus the benchmark over about 300 trading days with known returns (for example a constant daily growth rate), so the expected label, return and drawdown can be computed by hand. Alternative: commit a small slice of real data. Rejected, because Yahoo data may not be redistributed, and hand-checkable numbers make better assertions than real data.

**2. Test the pure functions, one test module per source module.**

| Test module | Function under test | What it pins down |
| --- | --- | --- |
| `test_dataset.py` | `excess_return_labels`, `split_by_time` | label = stock minus benchmark forward return; `label_end`; purging at the validation and test starts |
| `test_features_prices.py` | `price_features` | `ret_*`, `rel_ret_*` relative to the benchmark; the benchmark row is not a feature row |
| `test_features_fundamentals.py` | `fiscal_year_snapshots`, `add_fundamentals` | a filing is visible only from the next day (`allow_exact_matches=False`); the 450-day staleness limit |
| `test_quality.py` | `check_prices`, `check_coverage`, `check_fundamentals` | the ×10 corrupted batch from `scripts/break_batch.sh`; a missing ticker; a ticker listed mid-batch is not flagged |
| `test_transform.py` | `clean_prices`, `clean_fundamentals`, `period_type` | the three cleaning rules of design.md 5.2 |
| `test_metrics.py` | `pinball_loss`, `evaluate` | known values; coverage of a perfect forecast |
| `test_baseline.py` | `MomentumBaseline` | quantiles do not cross; a row without `ret_12m` gets the unconditional quantiles |
| `test_rnn.py` | `QuantileRNN` smoke test | skipped with `pytest.importorskip("torch")` |

**3. Ruff for both lint and format.**
`ruff format --check` is added as `make format-check`. Ruff is already a dev dependency, so nothing new is installed. Alternative: black. Rejected, because it would add a second tool doing the same job.

**4. One workflow `ci.yml` with sequential steps, not a job matrix.**
The steps are `make setup` → `make lint` → `make format-check` → `make test`. The uv cache (`astral-sh/setup-uv` with `enable-cache: true`) keeps installation fast. Alternative: separate parallel jobs. Rejected, because each job would install the environment again, and total time is what matters.

**5. Branch protection via the GitHub settings, documented rather than scripted.**
Require the `ci` status check on `main` and require pull requests. It can be set in Settings → Branches or with `gh api`. The README states the rule. Pushing tag commits (`lab-3`) is unaffected.

## Risks / Trade-offs

- [Synthetic data hides edge cases that real data has (gaps, splits, delistings)] → Each known real incident gets a regression test with a minimal reproduction (for example the AMP coverage case from the changelog of 2026-11-25).
- [Tests written after the code can enshrine current bugs] → Expected values are computed by hand from the definitions in design.md, not copied from the code's output. A disagreement is a bug to fix in a separate commit, not a test to adjust.
- [Branch protection slows a single developer down] → The cost is one pull request per change, which matches the one-OpenSpec-change-per-branch workflow. An admin can still bypass it in an emergency.
- [The uncommitted `universe.py` edit fails the new format check] → It is replaced by the benchmark change; until then it is formatted or reverted before the first CI run.

## Migration Plan

1. Add the tests and the Makefile targets on a branch; run `make test` locally.
2. Replace `lint.yml` with `ci.yml` in the same branch; open a pull request and check that CI is green.
3. Merge, then enable branch protection on `main` with the `ci` check required.
4. Rollback: revert the merge commit; the old `lint.yml` returns.
