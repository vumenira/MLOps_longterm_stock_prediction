# Design

## Context

- The corpus was named in Lab 1 (design.md 5.2): 10-K filings on EDGAR. `ingest/filings.py` already calls `data.sec.gov` (XBRL facts) with the SEC User-Agent from the bundle variable `sec_user_agent`; reachability of `data.sec.gov` from Free Edition serverless was verified on 2026-11-16. The filing documents themselves are served from `www.sec.gov/Archives`, which has not been checked.
- design.md 6.2 planned Databricks Vector Search and Foundation Model APIs (FMAPI) for Lab 3. Free Edition allows one Vector Search endpoint, and its daily compute quota is shared with Labs 4 and 5. Running out means redoing the project locally.
- MLflow is the managed server; the forecasting runs are in the experiment `stock_quantiles`. `model/tracking.py` already hashes a config with SHA-256 (`config_hash`).
- The CPU PyTorch wheel is already installed in serverless jobs through the bundle variables `torch_x86` and `torch_arm`.
- Lab 4 will run the LLM service as a thin container in Minikube that calls the LLM over HTTP; the embedding model and the index must fit on a CPU in well under 1 GB.

## Goals / Non-Goals

**Goals:**
- Every requirement of Lab 3 met with evidence a reviewer can rerun.
- Minimal Free Edition compute: serverless only for the index build; evaluation from the laptop.
- Code shaped for Lab 4 (a thin query service) and Lab 5 (retriever and explanation as agent tools).

**Non-Goals:**
- No serving endpoint, API or UI for the Q&A (Lab 4).
- No 10-Q documents, no history of older 10-Ks, no companies beyond the 12 of Lab 2.
- No re-ranking, hybrid search or query rewriting.
- No measured evaluation of the explanation (job B): it is logged and reviewed by hand only.

## Decisions

**1. Corpus: latest 10-K, Items 1A and 7, for the 12 Lab 2 companies.**
24 documents. At roughly 10–15 thousand words per Item 1A and Item 7, this gives on the order of 800–1,200 chunks of 300 words, above the "few hundred" the lab asks for, and still seconds to embed on a CPU. The 12 companies keep the corpus tied to the forecasts that have the longest history. Alternatives: Item 1A for all 100 stocks (about 4× more text and SEC requests for little gain in measurement), or including 10-Qs (mostly repeat the 10-K).

**2. Corpus extraction.**
The EDGAR submissions API (`data.sec.gov/submissions/CIK<cik>.json`) gives the latest 10-K's accession number and primary document; the HTML comes from `www.sec.gov/Archives/edgar/data/...`. HTML → text with BeautifulSoup (`lxml` parser). A section is the text between its heading (`Item 1A` / `Item 7`) and the next item heading (`Item 1B` or `Item 2` / `Item 7A` or `Item 8`). HTML → text puts line breaks only after block elements, so a cross-reference such as "see Item 1A" stays inside its sentence and is never a heading. The table of contents and running page headers also match the headings, so the section is the **longest** span from a start heading to the next end heading (a table-of-contents entry or a page header gives a short span). The heading patterns are regular expressions in the `index` section of the configuration, so they are part of `index_sha`. JPM and CVX only refer to their MD&A under Item 7 and print it in an annual-report part, so they have per-company start and end patterns (`section_overrides`). Measured on 2026-12-04: 24 sections, 292 thousand words, JPM's MD&A the largest at 58 thousand. A quality gate (minimum length per section, both sections present for each company) fails the build before the index is replaced. The raw HTML is kept in the bronze Volume under `raw/filings_text/`, so a rebuild does not need EDGAR. SEC filings are public, so a sample of the extracted text (one company) is committed as a test fixture.

**3. No Vector Search endpoint: vectors in a Delta table, exact cosine search in numpy.**
With about 1,000 chunks and a ticker filter, a query compares against about 80 vectors: an exact search takes microseconds and needs no index structure. The Delta table `gold.filing_chunks` (chunk id, doc id, ticker, section, offsets, text, embedding, `index_sha`) is the index. Its Delta version is the index version, logged on every run, in the same way as `data_version` for the forecasting models. Alternatives: Vector Search (keeps an endpoint running that counts against quota, plus sync to manage, and Free Edition allows only one endpoint), pgvector or Qdrant (a separate service to run, see the platform decision in design.md 6.1). All three are listed in design.md 7.1.

**4. Embeddings: `sentence-transformers/all-MiniLM-L6-v2` on CPU.**
384 dimensions, about 90 MB, the reference in the lab text. It runs inside the `build_index` job (CPU PyTorch is already available there) and locally for the questions. Vectors are L2-normalized, so cosine similarity is a dot product. It is installed through a new dependency group `rag`, so CI does not need PyTorch. Alternative: the FMAPI embedding endpoint (no model download, but every query depends on the API and on quota, and switching models is harder to compare).

**5. Chunking by words with overlap.**
Default 300 words with 50 words of overlap, cut at the nearest sentence end where possible. Each chunk keeps character offsets in its document, which lets the metrics decide relevance by overlap with the evidence passage (Decision 8), independent of the chunk settings.

**6. One configuration file and two hashes.**
`src/mlops_longterm_stock_prediction/configs/rag.yml` has three sections: `index` (corpus tickers, sections, chunk size, overlap, embedding model, minimum section length), `retrieval` (top-k), and `llm` (base URL, answer model, judge model, question-generation model, temperature, max tokens, prices per million tokens with their source and date). `index_sha` hashes only the `index` section: a mismatch with the table means the index is stale, while changing top-k or the LLM needs no rebuild. `config_sha` hashes the whole file and is logged on each run. Prompt files live in `src/mlops_longterm_stock_prediction/prompts/` and are hashed with SHA-256 of their bytes.

**7. LLM: Databricks Foundation Model APIs through the OpenAI client.**
FMAPI pay-per-token endpoints are OpenAI-compatible, so the code uses `openai.OpenAI(base_url=<workspace>/serving-endpoints, api_key=<token>)`. The host and token come from the local Databricks CLI profile through `databricks-sdk`; nothing is stored in the repository. Lab 4 changes only the base URL and the credential source. The exact model names (answer, judge, question generation) are chosen in a spike from the endpoints available on Free Edition. The judge and the generator must be from a different family than the answerer, to reduce the self-preference bias. Temperature 0 for answers and the judge.
Rejected alternative: self-hosted vLLM. On this Mac it means building a CPU image locally, about 7 GB of memory, and a 0.5–1.5 B model whose answers are far weaker. On a GPU it means a Colab or rented machine that a reviewer cannot rely on. The cost accepted with the API: the corpus leaves the laptop (it is public, so this is acceptable), and the provider can change the model behind a name (Decision 11).

**8. Evaluation set and relevance by evidence.**
`eval/filing_qa.jsonl`, 36 records (3 per company, spread over both sections): `id`, `ticker`, `question`, `doc_id`, `evidence` (a passage copied from the document), `reference_answer`, `generated_by`, `reviewed`. Generation: a script asks the question-generation model, with a versioned prompt, for paraphrased questions from sampled passages. A person then reads every record and rewrites as needed. A chunk is relevant if its character span overlaps the evidence span (the evidence is located in the document text at evaluation time). A CI test enforces the "no company name, no ticker, no five-word overlap with the evidence" rule, and that there are at least 30 records with all fields.

**9. Metrics.**
- Hit rate@k: the share of questions with at least one relevant chunk in the top k.
- MRR@k: the mean of 1/rank of the first relevant chunk, 0 if none.
- Answer metric: the judge scores each answer 1–5 against the reference answer (correctness, and whether it is supported by the given chunks); the mean is normalized to 0–1. The judge also flags answers that cite a chunk id that was not provided (hallucinated source).
- Judge check: 12 answers are scored by hand with the same rubric, and agreement (exact and within ±1) is logged.

**10. Runs and the sweep.**
A new experiment `filing_qa`. Run kinds, each tagged `run_kind`:
1. `baseline_no_retrieval` — the same questions, a prompt without context, the judge score.
2. `retrieval_only` — top-k sweep over 1, 3, 5, 10, retrieval metrics only, no LLM calls, practically free.
3. `rag` — the full answers for top-k 3, 5 and 10, with the judge.
4. `explain_demo` — job B on a few forecasts.

Top-k is the swept parameter because it needs no rebuild. A chunk-size sweep (200/300/500) is optional: it re-chunks and re-embeds from the corpus snapshot on the laptop, so it costs no serverless compute.

**11. Cost and latency.**
For each call: wall-clock latency, and `usage.prompt_tokens` and `usage.completion_tokens` as reported (this includes any hidden reasoning tokens). Per run: totals, means per request, p50 and p95 latency, actual cost (0 USD on Free Edition) and list-price cost = tokens × prices from the config. Every question is a different prompt, so the first call of a run is cold and most calls do not share a cached prefix. Each run also logs the provider's model identifier from the response, so a change of the model behind a name shows up in the run tags.

**12. Where things run.**
- `make index` → Databricks job `build_index`: download → sections → quality gate → chunks → embeddings → `silver.filing_sections`, `gold.filing_chunks`, plus a Parquet snapshot of the chunks in a new UC Volume `gold.rag`. It prints the document and chunk counts.
- `make eval` (laptop, `uv sync --group rag`): downloads the snapshot through the Files API (no compute), checks `index_sha`, embeds the questions, calls FMAPI, and logs to the managed MLflow (`tracking_uri=databricks`). No serverless compute is used.
- `make explain TICKER=...` (laptop): job B, logged as a run. The forecast comes from a small JSON of recent champion predictions; Lab 4 replaces it with the live predictions table.
- If `www.sec.gov` is not reachable from serverless, the download step runs on the laptop and uploads the HTML to `raw/filings_text/`. This is the fallback already documented in design.md 6.9, and the rest of the job is unchanged.

**13. Code layout.**
`src/mlops_longterm_stock_prediction/rag/`: `corpus.py` (EDGAR download, section extraction, gate), `chunking.py`, `embedding.py` (lazy import of sentence-transformers), `index.py` (index settings, hash, snapshot I/O, search), `llm.py` (client, call with timing and usage), `prompts.py` (load and hash), `evaluate.py` (metrics, judge, runs, sweep), `explain.py`. The pure parts (chunking, metrics, hashing, section extraction on the fixture, eval-set rules) are tested in CI.

## Risks / Trade-offs

- [`www.sec.gov` blocked from serverless] → Laptop download plus upload to the Volume (Decision 12). The spike decides this before the job is written.
- [Free Edition FMAPI has few models or low rate limits] → The spike lists the endpoints. Calls are sequential with retry and backoff. The evaluation is about 300 calls in total and can be split over days.
- [Section extraction breaks on an unusual 10-K layout] → The quality gate fails loudly; a per-company override of the heading pattern in the config; the committed fixture covers the table-of-contents case.
- [The judge is biased or wrong] → A different model family from the answerer, temperature 0, a versioned prompt, and agreement with the hand-scored sample is reported.
- [Questions generated by an LLM are too easy] → The five-word and name rules are enforced in CI, and every question is reviewed by hand. If hit rate@5 is still close to 1.0, the questions are hardened before the sweep.
- [The ticker filter makes retrieval too easy] → About 80–100 chunks per company keeps the search non-trivial. MRR shows ranking quality even when hit rate saturates.
- [Index served in Lab 4 differs from the evaluated one (training-serving skew of retrieval)] → `index_sha` check plus the Delta version of `gold.filing_chunks` logged on every run.
- [The latest 10-K changes when a company files a new one] → The corpus records accession numbers. A rebuild after a new filing changes the Delta version and the counts, and the README states which accession numbers the evaluation used.

## Migration Plan

Additive: new tables, volume, job, experiment and files; nothing existing changes. Deploy with `make deploy`, then `make index`, then `make eval`. Rollback: remove the `index` job resource and drop the two tables and the volume; the forecasting system is unaffected.
