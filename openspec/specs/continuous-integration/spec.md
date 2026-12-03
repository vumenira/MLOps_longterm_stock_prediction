# continuous-integration Specification

## Purpose

Automatic checks that every change to the repository must pass before it reaches `main`, so that a reviewer can trust that the code on `main` builds, is linted and keeps its tested behavior.

## Requirements

### Requirement: Checks run on every push and pull request
The repository SHALL run the same CI checks on every push to any branch and on every pull request: dependency installation from the lock file, lint, format check and the test suite. The CI result SHALL fail if any of these steps fails.

#### Scenario: Failing test fails CI
- **WHEN** a commit makes one test fail and is pushed
- **THEN** the CI run for that commit is reported as failed on GitHub

#### Scenario: Unformatted code fails CI
- **WHEN** a commit contains a Python file that the formatter would change
- **THEN** the CI run fails at the format check

### Requirement: Local commands match CI
Each CI step SHALL be a Makefile target (`make setup`, `make lint`, `make format-check`, `make test`), so that a developer runs exactly the same checks locally before pushing.

#### Scenario: Running checks locally
- **WHEN** a developer runs `make setup && make lint && make format-check && make test` on a clean clone
- **THEN** the commands succeed on the same commit on which CI is green

### Requirement: Tests do not depend on external systems
The test suite SHALL run without a Databricks workspace, without network access and without raw market data. Test inputs SHALL be synthetic data created by the tests.

#### Scenario: Clean clone without credentials
- **WHEN** the tests run on a clean clone with no Databricks configuration and no `data_sample/` directory
- **THEN** every test either passes or is skipped for a documented reason, and none fails for lack of data or credentials

### Requirement: Core pipeline behavior is covered by tests
The test suite SHALL cover the label computation, the purged time split, the price features relative to the benchmark, the quality gate, the point-in-time join of fundamentals, the pinball loss and coverage metrics, and the momentum baseline.

#### Scenario: Excess-return label on known prices
- **WHEN** a stock rises by 10% and the benchmark by 5% over the label horizon
- **THEN** the label for that row equals 0.05

#### Scenario: Quality gate rejects a corrupted batch
- **WHEN** one adjusted close in a batch is multiplied by 10
- **THEN** the price quality check returns a failure that names the ticker and the date

#### Scenario: Filing is not visible on its filing date
- **WHEN** a 10-K is filed on day D
- **THEN** the features for day D do not use it, and the features for the next trading day do

#### Scenario: Purged split leaves no overlapping labels
- **WHEN** the time split is applied to rows whose label windows cross the validation start
- **THEN** those rows are not in the training set

### Requirement: Optional heavy dependencies are skipped, not required
Tests that need a dependency installed only in training jobs (PyTorch) SHALL be skipped when that dependency is missing, and SHALL run when it is installed.

#### Scenario: PyTorch not installed
- **WHEN** the tests run in an environment without PyTorch
- **THEN** the sequence-model tests are reported as skipped and the run still passes

### Requirement: Main branch accepts only green changes
Changes SHALL reach `main` through pull requests, and `main` SHALL require the CI check to pass before a merge.

#### Scenario: Merge with failing CI is blocked
- **WHEN** a pull request into `main` has a failed CI check
- **THEN** GitHub does not allow it to be merged
