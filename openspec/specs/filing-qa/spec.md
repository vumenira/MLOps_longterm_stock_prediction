# filing-qa Specification

## Purpose

Lets the portfolio analyst ask what a company's own filings say about a topic, and get a short explanation of a forecast grounded in those filings, from an LLM whose prompts and settings are versioned like model code.

## Requirements

### Requirement: Answer a question about a company from its filings
Given a ticker and a question, the system SHALL retrieve the top-k chunks of that company, send them with the question to the LLM using the retrieval prompt file, and return the answer together with the ids of the chunks it was given.

#### Scenario: Answer with sources
- **WHEN** the analyst asks for ticker JNJ "what does the company say about the outcome of product liability lawsuits?"
- **THEN** the response contains an answer and the list of chunk ids that were placed in the prompt

#### Scenario: Evidence not in the retrieved text
- **WHEN** the retrieved chunks do not contain information that answers the question
- **THEN** the answer says that the filing excerpts do not cover it, instead of answering from outside knowledge

### Requirement: Explain a forecast from filings
Given a forecast for a ticker (as-of date, the five quantiles and the model version), the system SHALL retrieve risk-related chunks of that company and produce a short explanation for the analyst using the explanation prompt file. The explanation SHALL state the forecast numbers it was given and cite the chunk ids it used.

#### Scenario: Wide forecast interval
- **WHEN** an explanation is requested for a forecast whose 10th and 90th percentiles are far apart
- **THEN** the explanation repeats the given quantiles and relates the width to risks quoted from the cited chunks, without inventing other numbers

### Requirement: Prompts are versioned files
Every prompt the system sends (no-retrieval baseline, retrieval answer, forecast explanation, judge, question generation) SHALL be read from a file in the repository, never from a string in code. Each LLM run SHALL log the SHA-256 hash of every prompt file it used.

#### Scenario: Prompt edited
- **WHEN** a prompt file is edited and the evaluation is run again
- **THEN** the new run logs a different prompt hash, and the earlier run keeps its hash and its prompt file as an artifact

### Requirement: Endpoint and model come from configuration
The LLM endpoint address, model names and generation parameters (temperature, maximum output tokens) SHALL be read from the configuration file, and credentials SHALL be read from the environment or the local Databricks CLI profile, never from the repository.

#### Scenario: Switching the model
- **WHEN** the answer model name in the configuration is changed
- **THEN** the next run uses the new model without a code change, and logs the new model name

#### Scenario: No credentials in the repository
- **WHEN** the repository and its history are searched for API tokens
- **THEN** none are found

### Requirement: An answer reports its citation checks
Every answer the system returns SHALL come with the chunk ids it cites, the cited ids that were not among the chunks given, and whether it is a refusal, computed by code from the answer text.

#### Scenario: Answer cites a chunk it was not given
- **WHEN** the answer's sources line names a chunk id that was not in the prompt
- **THEN** the response lists that id among the unknown citations

#### Scenario: Refusal
- **WHEN** the answer is exactly the refusal sentence of the answer prompt
- **THEN** the response marks it as a refusal and lists no citations
