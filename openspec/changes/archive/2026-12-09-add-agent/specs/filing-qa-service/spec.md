# Spec Delta

## ADDED Requirements

### Requirement: Retrieve endpoint
The LLM service SHALL accept a POST to `/retrieve` with a ticker, a query and an optional k. It SHALL return the top-k chunks of that ticker's 10-K, each with its chunk id, section, similarity score and text, and the `index_sha`. It SHALL make no LLM call. It SHALL use the same index and the same default k as `/ask`.

#### Scenario: Chunks returned
- **WHEN** a client posts ticker JNJ and the query "product liability lawsuits"
- **THEN** the response has the configured number of JNJ chunks in descending score order, and no tokens are counted on `/metrics`

#### Scenario: Unknown ticker
- **WHEN** the ticker is not in the index
- **THEN** the service answers 422 naming the ticker and listing the tickers the index covers

#### Scenario: Service not ready
- **WHEN** the index is not loaded
- **THEN** `/retrieve` answers 503 with the readiness reason

### Requirement: Retrieve metrics
The LLM service SHALL count `/retrieve` requests by status on `/metrics`, separately from `/ask`.

#### Scenario: Retrieve counted
- **WHEN** an agent calls `/retrieve` three times
- **THEN** the request counter for the path `/retrieve` grows by three
