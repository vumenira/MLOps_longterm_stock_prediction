# Proposal

## Why

Lab 3 asks for an LLM component that is engineered like the Lab 2 model: versioned configuration and prompts, runs in the same tracking server, a rerunnable evaluation set, and measured cost and latency. Our project forecasts numbers, so the LLM does an auxiliary job over a corpus. The corpus was named in Lab 1 (design.md 5.2): the 10-K filings of the forecasted companies. An analyst who sees a wide or skewed forecast wants to know what the company itself says about its risks; today the system cannot answer that.

## What Changes

- **Filing corpus.** The Risk Factors (Item 1A) and MD&A (Item 7) sections of the latest 10-K of the 12 Lab 2 companies, downloaded from EDGAR, stored as a Delta table with one row per section.
- **Retrieval index.** Sections are split into overlapping chunks, embedded with a small local sentence-transformers model and stored in a Delta table with their vectors. Retrieval is exact cosine similarity, filtered to the ticker the analyst asks about. One command (`make index`) rebuilds the corpus and the index and prints the document and chunk counts.
- **One configuration file** (`src/mlops_longterm_stock_prediction/configs/rag.yml`): chunk size, overlap, embedding model, top-k, the LLM endpoint and model names, generation parameters, and token prices.
- **Filing Q&A (job A).** Question + ticker → top-k chunks → LLM with a versioned prompt → answer with cited chunk ids.
- **Forecast explanation (job B).** A forecast (five quantiles) + retrieved risk chunks → a short explanation for the analyst, from a separate versioned prompt. It is demonstrated and logged, but not part of the measured evaluation.
- **LLM baseline.** The same questions answered without retrieval (zero-shot), logged as a run, so the value of retrieval is a number.
- **Evaluation.** A committed evaluation set of at least 36 paraphrased questions (3 per company) with evidence and reference answers. Hit rate@k and MRR are computed by our code; answers are scored by an LLM judge with a versioned prompt, checked against a hand-scored sample. Top-k is varied over 1, 3, 5 and 10, and the results go into one table.
- **Cost and latency.** Every run logs tokens in and out as reported by the API, the cost (actual: 0 USD on Free Edition; list-price equivalent from the config), and p50/p95 latency over at least ten calls including a cold one.
- **Inference choice.** Databricks Foundation Model APIs (an OpenAI-compatible API). Self-hosted vLLM is the rejected alternative, with the reasons in the design document.
- **Quota.** No Vector Search endpoint, and the evaluation runs from the laptop (it calls the LLM API and logs to the managed MLflow over HTTP), so evaluation does not use serverless compute.
- Docs: design.md 5.1, 5.3, 5.4, 6.1 (retrieval diagram), 6.3, 6.7, 7.1, 7.2; README section, the Lab 3 scorecard rows; tag `lab-3`.

## Capabilities

### New Capabilities
- `filing-retrieval`: the 10-K corpus, its chunking and embedding into an index that one command rebuilds, and ticker-filtered top-k retrieval, all driven by one configuration file.
- `filing-qa`: answering an analyst's question about a company and explaining a forecast from retrieved filing text, with prompts as versioned files.
- `llm-evaluation`: the evaluation set and the tracked runs that measure retrieval, answers, tokens, cost and latency, including the no-retrieval baseline and the one-parameter sweep.

### Modified Capabilities
<!-- none: no specs exist yet -->

## Impact

- New code: `src/mlops_longterm_stock_prediction/rag/` (corpus, chunking, embedding, retrieval, LLM client, prompts and hashing, evaluation), `src/mlops_longterm_stock_prediction/configs/rag.yml`, `src/mlops_longterm_stock_prediction/prompts/*.md`, `eval/filing_qa.jsonl`, `jobs/build_index.py`, `resources/index_job.yml`.
- New data: Delta tables `silver.filing_sections` and `gold.filing_chunks`; raw 10-K HTML under the bronze Volume `raw/filings_text/`.
- New MLflow experiment `filing_qa` (same managed MLflow server as `stock_quantiles`).
- New dependencies: `openai` (client for the OpenAI-compatible API), `databricks-sdk` (authentication), `beautifulsoup4` and `lxml` (HTML), and `sentence-transformers` in a separate dependency group, so CI stays light.
- Makefile: `index`, `eval`, `explain`. Tests for chunking, retrieval metrics, prompt hashing and the evaluation-set rules run in CI.
- Depends on `add-ci-tests` (tests) and `fix-total-return-benchmark` (the explanation describes the corrected forecasts).
- Free Edition use: one `build_index` job run per index rebuild (a few minutes of serverless); about 300 LLM API calls for the whole evaluation.
