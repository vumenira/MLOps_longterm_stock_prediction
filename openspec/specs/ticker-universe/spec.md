# ticker-universe Specification

## Purpose

Defines which companies the system covers and how a company that leaves the market (acquisition, take-private, bankruptcy) is recorded, so that ingestion keeps working and the history of that company stays in the training data.

## Requirements

### Requirement: Delisting is recorded in the universe
Each universe member SHALL carry an optional delisting date. A member without a date is listed; a member with a date is delisted from that date on and stays a member of the universe.

#### Scenario: AES after its take-private
- **WHEN** the universe is loaded
- **THEN** AES has the delisting date 2026-12-02, every other member has none, and the universe still has 100 members

### Requirement: Price ingestion expects only listed tickers
Price extraction SHALL request, and the quality gate SHALL expect, only the benchmark and the listed universe members. A delisted member missing from a price batch SHALL not fail the gate.

#### Scenario: Batch without a delisted ticker
- **WHEN** a price batch contains every listed member and the benchmark but no AES rows
- **THEN** the quality gate does not report AES as missing

#### Scenario: Listed ticker still missing
- **WHEN** a price batch lacks a listed member
- **THEN** the quality gate fails and names that ticker

### Requirement: Fundamentals of delisted members are still extracted
SEC fundamentals extraction SHALL cover every universe member, listed or delisted.

#### Scenario: Filings for a delisted member
- **WHEN** a filings batch is extracted after 2026-12-02
- **THEN** AES facts filed in the batch interval are included

### Requirement: History of delisted members stays in features and labels
Feature and label rows SHALL be produced for a delisted member from the prices already stored, up to its last stored trading day. No rows SHALL be produced for dates after it.

#### Scenario: Features rebuilt after delisting
- **WHEN** features are rebuilt from a price table whose AES rows end on 2026-11-24
- **THEN** the feature table has AES rows up to 2026-11-24 and none after
