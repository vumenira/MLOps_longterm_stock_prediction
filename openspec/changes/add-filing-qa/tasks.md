# Tasks

## 1. Spike: what Free Edition allows

- [x] 1.1 List the Foundation Model API endpoints of the workspace (`databricks serving-endpoints list`) and send one chat request through the OpenAI client from the laptop; pick the answer model and a judge/generation model from a different family; verify a response with `usage` tokens and record the names and the date in design.md 6.2
- [x] 1.2 From a one-off serverless task, fetch one 10-K HTML from `www.sec.gov/Archives` with the SEC User-Agent; verify the HTTP status and decide between the in-job download and the laptop fallback (design Decision 12); record the result in design.md 6.2
- [x] 1.3 Look up the list prices per million input and output tokens for the chosen models on a paid workspace; verify they are written to `src/mlops_longterm_stock_prediction/configs/rag.yml` with the source URL and the date

## 2. Configuration, prompts and dependencies

- [x] 2.1 Add the dependency group `rag` (`sentence-transformers`) and the main dependencies `openai`, `databricks-sdk`, `beautifulsoup4`, `lxml`; verify `make setup` still installs without PyTorch and `uv sync --group rag` installs it
- [x] 2.2 Create `src/mlops_longterm_stock_prediction/configs/rag.yml` (sections `index`, `retrieval`, `llm`) and a loader with `index_sha` (hash of the `index` section) and `config_sha`; add tests that changing top-k does not change `index_sha` and changing the chunk size does; verify `make test` passes
- [x] 2.3 Create the prompt files `src/mlops_longterm_stock_prediction/prompts/answer_no_retrieval.md`, `src/mlops_longterm_stock_prediction/prompts/answer_rag.md`, `src/mlops_longterm_stock_prediction/prompts/explain_forecast.md`, `src/mlops_longterm_stock_prediction/prompts/judge.md`, `src/mlops_longterm_stock_prediction/prompts/generate_questions.md` and `rag/prompts.py` (load and SHA-256 of the bytes); add a test that a one-byte edit changes the hash; verify `make test` passes

## 3. Corpus

- [x] 3.1 Implement `rag/corpus.py`: the latest 10-K for a CIK from the submissions API, download of the primary document, HTML to text, extraction of Item 1A and Item 7 (longest span between a start and an end heading; per-company overrides for JPM and CVX); commit one company's extracted sections as a fixture; add tests that the table-of-contents heading is skipped and both sections are found in the fixture; verify `make test` passes
- [x] 3.2 Add the corpus quality gate (both sections per company, minimum length from the config) with a test that a missing section fails with the ticker and item in the message; verify `make test` passes

## 4. Chunks, embeddings and the index

- [x] 4.1 Implement `rag/chunking.py` (words, overlap, sentence-end cuts, character offsets); add tests for overlap, maximum size, offsets that slice back to the chunk text, and a short document giving one chunk; verify `make test` passes
- [x] 4.2 Implement `rag/embedding.py` with a lazy import of sentence-transformers and L2-normalized output; add a test guarded by `pytest.importorskip("sentence_transformers")`; verify it is skipped in CI and passes locally with the `rag` group
- [x] 4.3 Implement `rag/index.py`: build the chunk table, write and read the Parquet snapshot, `index_sha` check, ticker-filtered top-k by dot product; add tests with tiny hand-made vectors (order, the filter, the stale-index error); verify `make test` passes

## 5. Index build job

- [x] 5.1 Add `jobs/build_index.py` and `resources/index_job.yml` (the `build_index` job with CPU PyTorch from the bundle variables, writing `silver.filing_sections`, `gold.filing_chunks` with 365-day retention and the snapshot in a new UC Volume `gold.rag` in `resources/storage.yml`), and `make index`; verify `databricks bundle validate` passes
- [x] 5.2 Deploy and run `make index`; verify the job prints 24 documents and the chunk count, `gold.filing_chunks` has one `index_sha`, and the snapshot file exists in the Volume
- [x] 5.3 Run `make index` a second time; verify the same document and chunk counts (idempotent rebuild); record the counts, the accession numbers and the command in the README

## 6. LLM client, Q&A and explanation

- [x] 6.1 Implement `rag/llm.py`: an OpenAI client on the FMAPI base URL with credentials from the Databricks CLI profile, a call wrapper that returns text, reported tokens, the provider's model id and latency, with retry and backoff; add a test of the wrapper with a fake client; verify `make test` passes
- [x] 6.2 Implement the Q&A path (question + ticker → top-k → `answer_rag.md` → answer + chunk ids) and the no-retrieval path; verify one live question for one ticker from the laptop returns an answer with chunk ids
- [x] 6.3 Implement `rag/explain.py` and `make explain TICKER=...` with forecasts from `eval/forecast_examples.json` (recent `champion` predictions for a few tickers, exported once and committed); verify one explanation repeats the given quantiles and cites chunk ids, and is logged as an `explain_demo` run with the prompt hash

## 7. Evaluation set

- [x] 7.1 Generate candidate questions with `src/mlops_longterm_stock_prediction/prompts/generate_questions.md` and the generation model from sampled passages of each company; verify the raw output is saved with the prompt hash
- [x] 7.2 Review every candidate by hand: rewrite to remove names and quotations, fix the evidence and the reference answer, keep 3 per company (36 in all) in `eval/filing_qa.jsonl` with `generated_by` and `reviewed`; verify the count
- [x] 7.3 Add the CI test of the evaluation-set rules (at least 30 records, all fields present, no ticker or company name, no five-word overlap with the evidence) and a local check that every evidence passage is found in its document; verify both pass

## 8. Evaluation runs

- [x] 8.1 Implement `rag/evaluate.py`: relevance by overlap with the evidence span, hit rate@k and MRR@k, the judge call and its score parsing, latency percentiles, token totals, cost from the config, and MLflow logging of all parameters, tags and prompt artifacts listed in the `llm-evaluation` spec; add tests of the metrics on hand-made rankings (a hit at rank 2 gives RR 0.5, no hit gives 0) and of the percentiles; verify `make test` passes
- [x] 8.2 Add `make eval` with a mode argument (`baseline`, `retrieval`, `rag`); run `baseline`; verify a `baseline_no_retrieval` run in the experiment `filing_qa` with the judge score, tokens, cost, p50 and p95
- [x] 8.3 Run the `retrieval` sweep for top-k 1, 3, 5, 10; verify four runs with identical settings except top-k; if hit rate@5 is close to 1.0, harden the questions (task 7.2) and rerun
- [x] 8.4 Run `rag` for top-k 3, 5 and 10; verify three runs with retrieval and answer metrics, tokens, cost and latency
- [x] 8.5 Score 12 answers by hand with the judge's rubric and log the agreement (exact and within ±1) to the chosen `rag` run; verify the metrics appear in MLflow
- [ ] 8.6 Optional: a chunk-size sweep (200, 300, 500 words) on the laptop from the corpus snapshot; verify three runs with distinct `index_sha`

## 9. Design document, README and submission

- [x] 9.1 Update design.md: 5.1 (the LLM's job, the corpus with size, source and public status), 5.3 (retrieval and the LLM), 5.4 (evaluation set, metrics, judge, sweep), 6.1 (the retrieval pipeline and evaluation loop diagrams with our names), 6.2 (vector store and inference rows as built), 6.3 and 6.7 (measured latency, tokens and cost; the inference-choice paragraph), 7.1 (Vector Search, pgvector/Qdrant, vLLM, FMAPI embeddings rejected), 7.2 (the results table), 7.5 changelog; verify every number matches an MLflow run
- [ ] 9.2 Update the README: a Lab 3 section (how to run `make index`, `make eval`, `make explain`; the document and chunk counts; the results table; MLflow screenshots in `docs/img/`) and the three Lab 3 scorecard rows; verify on a clean clone that the commands in the README are the ones that ran
- [x] 9.3 Write `labs/lab-3-defense-answers.md` with the answers to Appendix 2 and "Show:" pointers to code and the Databricks UI (local file; `labs/` is git-ignored); verify every starred question is answered
- [ ] 9.4 Open a pull request; verify CI is green; merge, tag the merge commit `lab-3` and push the tag; verify the tag is visible on GitHub

## Workflow follow-up

- Archive the change with `/opsx:archive` after the defense, so its specs become the project's first main specs together with `continuous-integration` and `excess-return-target`.
