# Proposal

## Why

At the Lab 3 defense, the reviewer found the answer metric too coarse. The judge gives one 1–5 score and a flag for unknown chunk ids, so it cannot tell apart the failures the reviewer named:
- the model ignores the chunks;
- it uses the right information but does not answer the question;
- it leaves out details;
- it makes claims the chunks do not support.

The reviewer also asked for a hallucination rate and for citation coverage: whether the answer cites the right context. The judge is also known to be lenient on refusals (design.md 7.2: MSFT-3 and two refusals). Lab 4 adds per-request quality monitoring of the LLM service, so the code-computed part of these metrics should be pure functions that the service can reuse.

## What Changes

- **Judge rubric with separate dimensions.** A new version of `judge.md` scores each answer on these dimensions:
  - correctness, completeness and relevance, each 1–5;
  - `unsupported_claim`, the hallucination flag: a claim that is not in the excerpts;
  - `uses_context`: the answer relies on the excerpts, not on outside knowledge.

  A refusal scores correctness 1 whenever the reference answer has an answer. The judge no longer checks chunk ids; code does.
- **Metrics computed by code**, not by the judge:
  - citation validity: every cited id was given, moved from `explain.py` into Q&A;
  - citation hit: a cited chunk overlaps the evidence span;
  - share of answers with any citation;
  - refusal rate, overall and split by retrieval hit and miss;
  - hallucination rate split by retrieval hit and miss;
  - verbatim copy: the longest run of words shared with the evidence.
- **The reference answer never reaches the answering model.** This is stated explicitly and enforced by a test. It answers the reviewer's note "model reuses the ground truth": only the judge sees the reference.
- **Re-judging stored answers.** A new mode `make eval MODE=rejudge RUN_ID=<run>` reads the answers of an earlier `rag` (or baseline) run and judges them again with the current judge. Then the answers stay the same, and only the measurement changes. For `rag_k5` this is about 36 judge calls and no answer calls. The answer prompt does not change: the single `Sources:` line stays.
- **Per-dimension judge agreement.** The owner hand-scores at least 12 answers on the new dimensions. Agreement is logged per dimension.
- **Chunk-size sweep** (the open task 8.6 of Lab 3): chunk sizes of 200, 300 and 500 words. It is retrieval-only and runs on the laptop from the index snapshot, with no LLM calls and no Databricks compute. It gives three runs with distinct `index_sha` and a hit rate / MRR table.
- **Evaluation-set hash over content only.** `eval_set_sha` hashes the fields that define a question (id, ticker, question, document, evidence, reference answer), so a review note no longer changes it.
- **Lab 3 tails.** The owner confirmed the evaluation set and the hand scores:
  - the `reviewed` and `scored_by` fields are updated;
  - so is the sentence in design.md 7.2 that says the hand scores still await the owner's check.

  The archive of `add-filing-qa` and its three new main specs are committed on the same branch.
- **Documentation.** A new `docs/llm-evaluation.md` gives the full evaluation algorithm: the steps, each metric with its formula and an example, the judge rubric, and how to read `results.json`. It is linked from design.md 5.4 and the README. Results go to design.md 7.2 and the README.

## Capabilities

### New Capabilities
<!-- none -->

### Modified Capabilities
- `llm-evaluation`: the answer metric becomes a multi-dimension judge with per-dimension agreement. New requirements cover the code-computed citation, refusal, hallucination and verbatim metrics, re-judging stored answers, the reference-answer isolation, the chunk-size sweep, the content-only evaluation-set hash and the written evaluation method.
- `filing-qa`: an answer reports which chunk ids it cited and which of them were not given, and whether it is a refusal, so the Q&A command and the Lab 4 service expose the same checks as the evaluation.

## Impact

- **Code:**
  - `src/mlops_longterm_stock_prediction/rag/evaluate.py`: the judge parsing, the new metrics, `rejudge`, `chunk-sweep` and per-dimension agreement;
  - a new small module for citations, refusals and verbatim overlap, used by `qa.py`, `explain.py` and `evaluate.py`;
  - `rag/evalset.py`, for the content-only hash;
  - the `Makefile` `eval` target, which gets new modes and variables.
- **Prompts:** `prompts/judge.md` gets a new version. `answer_rag.md` and `answer_no_retrieval.md` are unchanged.
- **Data:**
  - `eval/filing_qa.jsonl` and `eval/hand_scores.jsonl`: metadata fields;
  - a new `eval/hand_scores_dimensions.jsonl` with the owner's per-dimension scores.
- **MLflow** (experiment `filing_qa`): new runs `rag_k5_rejudge` (and optionally the baseline and k = 3 / 10 re-judged on other days) and `retrieval_only_chunk{200,300,500}_k*`. The earlier runs stay as they are.
- **Tests:** judge parsing, citation and refusal metrics, verbatim overlap, the reference-isolation rule, the content-only hash, the re-chunking of the sweep, and per-dimension agreement. All of them run in CI without network.
- **Free Edition quota:** about 36 judge calls per re-judged run (about 0.4 DBU in `MODEL_SERVING`). The chunk sweep and the agreement step use no compute.
- **Docs:**
  - new `docs/llm-evaluation.md`;
  - design.md 5.4, 7.2, 7.5;
  - the README: the filing Q&A section and the scorecard row "LLM component evaluated".
