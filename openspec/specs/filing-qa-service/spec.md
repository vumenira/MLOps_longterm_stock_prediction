# filing-qa-service Specification

## Purpose
Serves the filing Q&A online as a thin service: retrieval runs inside the service, and the LLM is called over HTTP outside the cluster, with the same configuration and prompts as the evaluated Lab 3 component.

## Requirements

### Requirement: Ask endpoint
The LLM service SHALL accept a POST to `/ask` with a ticker and a question and SHALL return the answer, the chunk ids given to the model, the cited ids, the cited ids that were not given, whether the answer is a refusal, the model id reported by the provider, the tokens in and out and the latency.

#### Scenario: Question answered
- **WHEN** a client asks for ticker JNJ about product liability lawsuits
- **THEN** the response contains an answer with its cited chunk ids and the token counts reported by the provider

#### Scenario: Unknown ticker
- **WHEN** the ticker is not in the index
- **THEN** the service answers 422 naming the ticker and makes no LLM call

### Requirement: Readiness means the index is loaded
The LLM service SHALL report ready only after the index snapshot is loaded, its index settings hash matches the configuration, and the embedding model has embedded a test query.

#### Scenario: Snapshot missing
- **WHEN** the snapshot cannot be read at start-up
- **THEN** `/health/ready` returns 503 and the pod receives no traffic

#### Scenario: Stale index
- **WHEN** the snapshot was built with different index settings
- **THEN** `/health/ready` returns 503 with both hashes in the body

### Requirement: Same configuration as the evaluation
The LLM service SHALL read the model names, generation settings, top-k and prompt files from the same configuration file and prompt directory as the Lab 3 evaluation, and SHALL report their hashes on `/health/ready`.

#### Scenario: Hashes visible
- **WHEN** `/health/ready` is called on a ready service
- **THEN** it returns the `config_sha`, the `index_sha` and the hash of the answer prompt, equal to those logged by the evaluation runs on the same commit

### Requirement: LLM service metrics
The LLM service SHALL expose on `/metrics` the request count by status, the latency histogram, the tokens in and out, the refusal count and the count of answers with an unknown citation.

#### Scenario: Refusal counted
- **WHEN** an answer is the refusal sentence
- **THEN** the refusal counter grows by one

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
