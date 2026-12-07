# filing-retrieval Specification

## Purpose

Turns the companies' own 10-K filings into a searchable index and returns the passages most relevant to an analyst's question about one company, with every setting taken from one configuration file.

## Requirements

### Requirement: Corpus of 10-K sections
The corpus SHALL contain, for each company in the corpus list, the Risk Factors (Item 1A) and MD&A (Item 7) sections of its latest 10-K, as plain text. Each section SHALL be a document with a stable id built from ticker, fiscal year and section, and SHALL record the filing's accession number and filing date.

#### Scenario: Section extracted from a filing
- **WHEN** the corpus is built for a company whose latest 10-K is on EDGAR
- **THEN** the corpus has one Item 1A and one Item 7 document for it, with the accession number and filing date of that 10-K

#### Scenario: Table of contents is not taken as the section
- **WHEN** a filing's table of contents lists "Item 1A" before the section itself
- **THEN** the extracted document is the section body, not the table-of-contents line

### Requirement: Corpus quality gate
Building the corpus SHALL fail when a company has no section, or when a section is shorter than a configured minimum length, naming the company and the section.

#### Scenario: Section not found
- **WHEN** the Item 7 heading cannot be found in a company's filing
- **THEN** the build fails with a message naming the ticker and Item 7, and the index is not replaced

### Requirement: Chunking from configuration
Documents SHALL be split into chunks whose size and overlap come from the configuration file. Each chunk SHALL keep its document id, ticker, section and character offsets in the document.

#### Scenario: Overlapping chunks
- **WHEN** the chunk size is 300 words and the overlap 50 words
- **THEN** consecutive chunks of a document share 50 words and no chunk exceeds 300 words

### Requirement: One command rebuilds the index
One documented command SHALL rebuild the corpus, the chunks and their embeddings from the source filings, and SHALL print the number of documents and chunks. The index SHALL record the hash of its index settings (chunk size, overlap, embedding model) from the configuration.

#### Scenario: Reviewer rebuilds the index
- **WHEN** a reviewer runs the documented rebuild command
- **THEN** the command finishes with the document and chunk counts that the README states, and every chunk row carries the hash of the index settings

### Requirement: Ticker-filtered top-k retrieval
Given a question and a ticker, retrieval SHALL return the top-k chunks of that ticker's documents by cosine similarity between the question and chunk embeddings, with k from the configuration unless overridden, ordered by similarity.

#### Scenario: Retrieval stays within the company
- **WHEN** a question is asked for ticker KO with k = 5
- **THEN** five chunks are returned, all from KO documents, in descending similarity

### Requirement: Evaluation and serving use the same index settings
Every retrieval run SHALL use the embedding model and chunk settings of the index it reads, and SHALL refuse to run when the index-settings hash of the index differs from the one computed from the configuration in use. Changing top-k or the LLM settings SHALL not require a rebuild.

#### Scenario: Stale index
- **WHEN** the chunk size in the configuration is changed but the index is not rebuilt
- **THEN** retrieval fails with a message that the index was built with different index settings

#### Scenario: Top-k changed
- **WHEN** only top-k is changed in the configuration
- **THEN** retrieval runs on the existing index
