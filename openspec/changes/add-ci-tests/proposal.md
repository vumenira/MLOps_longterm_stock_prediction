# Proposal

## Why

The Lab 2 review pointed out that the pipeline has no real CI. A workflow exists (`.github/workflows/lint.yml`), but it only runs `ruff check`: there is no `tests/` directory, so a change can break the labels, the quality gate or the point-in-time join and still turn the check green. The scorecard row "Repository reproducible from a clean clone — CI is green" therefore proves little. This has to be fixed before the benchmark fix and Lab 3, so that both land with tests that guard them.

## What Changes

- Add a pytest suite for the platform-independent logic in `src/`: labels and time split, price features, the quality gate, the point-in-time join of fundamentals, pinball loss and coverage, the momentum baseline.
- Tests use small synthetic data built in the tests. They need no Databricks workspace, no network and no raw data (`data_sample/` is git-ignored and Yahoo data may not be redistributed).
- Add `make test` and `make format-check`. The CI workflow runs lint, the format check and the tests on every push and pull request.
- Rename the workflow from `lint` to `ci` and add a README badge and section that describes the checks.
- Work goes through pull requests into `main`. Branch protection on `main` requires the CI check to pass (a GitHub setting, documented in the README).
- The PyTorch sequence models are not tested in CI, because PyTorch is installed only in the training jobs. Their tests skip when PyTorch is missing.

## Capabilities

### New Capabilities
- `continuous-integration`: the automatic checks every change must pass before it reaches `main`, what they cover, and what they must not depend on.

### Modified Capabilities
<!-- none: no specs exist yet -->

## Impact

- New: `tests/` (pytest, shared synthetic fixtures in `tests/conftest.py`), `.github/workflows/ci.yml` (replaces `lint.yml`).
- Changed: `pyproject.toml` (pytest in the `dev` group, pytest settings), `Makefile` (`test`, `format-check`), `README.md` (CI section, badge, scorecard evidence), `docs/design.md` (7.5 changelog).
- The source code may need small fixes if a test finds a bug; each fix is a separate commit.
- No Databricks compute is used, so the Free Edition quota is not affected.
