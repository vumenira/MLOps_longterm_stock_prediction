# Tasks

## 1. Test setup

- [x] 1.1 Add `pytest` to the `dev` dependency group and `[tool.pytest.ini_options]` (testpaths `tests`) to `pyproject.toml`; verify `uv sync` installs it and `uv run pytest --collect-only` runs without errors
- [x] 1.2 Add `make test` (`uv run pytest`) and `make format-check` (`uv run ruff format --check .`) to the Makefile; verify both targets run locally
- [x] 1.3 Create `tests/conftest.py` with synthetic fixtures: a price panel of a few tickers plus the benchmark with known constant daily returns, and a small fundamentals frame with known filing dates; verify the fixtures load in a trivial test

## 2. Labels, split and features

- [x] 2.1 Write `tests/test_dataset.py`: label equals stock minus benchmark forward return on hand-computed values, `label_end` is horizon days later, the last horizon rows have no label, purged rows are dropped at the validation and test starts; verify `make test` passes
- [x] 2.2 Write `tests/test_features_prices.py`: `ret_*`, `vol_60d`, `max_drawdown_12m`, `rel_ret_3m` and `rel_ret_12m` on the synthetic panel, and no benchmark row in the output; verify `make test` passes
- [x] 2.3 Write `tests/test_features_fundamentals.py`: a 10-K filed on day D is not used on day D and is used on the next trading day, a 10-K older than 450 days gives null; verify `make test` passes

## 3. Pipeline quality and cleaning

- [x] 3.1 Write `tests/test_quality.py`: the ×10 corrupted batch fails with the ticker and date in the message, a missing ticker fails, a ticker listed mid-batch passes, nulls and `filed < period_end` in fundamentals fail; verify `make test` passes
- [x] 3.2 Write `tests/test_transform.py` for the three fundamentals cleaning rules of design.md 5.2 and for `clean_prices`; verify `make test` passes

## 4. Models and metrics

- [x] 4.1 Write `tests/test_metrics.py`: pinball loss on hand-computed values for q = 0.1 and 0.9, coverage, `interval_width_80`; verify `make test` passes
- [x] 4.2 Write `tests/test_baseline.py`: predicted quantiles are sorted, a row without `ret_12m` gets the unconditional training quantiles; verify `make test` passes
- [x] 4.3 Write `tests/test_rnn.py` as a smoke test guarded by `pytest.importorskip("torch")`; verify it is reported as skipped after `uv sync` and passes after `uv sync --all-groups`
- [x] 4.4 If any test exposes a bug, fix it in the source in a separate commit and note it in the design.md 7.5 changelog; verify the full suite passes

## 5. CI workflow and documentation

- [x] 5.1 Replace `.github/workflows/lint.yml` with `ci.yml` (name `ci`; steps `make setup`, `make lint`, `make format-check`, `make test`; uv cache on); verify with a pushed branch that the run is green and takes under about 2 minutes
- [x] 5.2 Verify that CI fails on purpose: push a temporary commit that breaks one assertion, confirm the red run, then drop the commit
- [x] 5.3 Update the README: CI badge, a "Tests and CI" section with the four make targets, what the tests cover and why they use synthetic data, and the scorecard Lab 1 row evidence; verify the badge renders on GitHub
- [x] 5.4 Add a design.md 7.5 changelog entry (CI with tests, the Lab 2 review comment it answers); verify the entry is present

## 6. Branch protection

- [ ] 6.1 Open a pull request with this change, merge it with CI green, then enable branch protection on `main` (require pull requests and the `ci` check); verify that the branch rule in GitHub Settings → Branches lists `ci` as required
