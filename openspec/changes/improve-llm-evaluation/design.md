# Design

## Context

- **Judging.** `rag/evaluate.py`:
  - `answer_and_judge` calls the answer model, then the judge (`judge`), then parses `{"score", "hallucinated_source", "reason"}` (`parse_judge`);
  - `answer_score` = (mean score − 1) / 4;
  - `hallucinated_source_rate` is the judge's own flag.
- **Per-question results.** Every `rag` and baseline run logs a per-question table `results.json`: `id`, `first_relevant_rank`, `retrieved`, `answer`, `chunk_ids`, `judge_score`, `hallucinated_source`, `judge_raw`, `answer_latency_s`. That is enough to judge the answers again, given the chunk texts.
- **Chunk texts.** They come from the index snapshot, `.cache/rag/chunks.parquet` downloaded through the Files API, so this uses no compute. The snapshot also carries the offsets that `document_texts` uses to rebuild each document, and `locate_evidence` gives the evidence span.
- **Citation parsing.** Today it exists only in `explain.py`: the `CHUNK_ID` regex, `cited` and `cited_unknown`. Q&A (`qa.py`) returns only the ids it was given.
- **Refusal sentence.** `answer_rag.md` instructs exactly: "The filing excerpts do not cover this."
- **Evaluation-set hash.** `eval_set_sha` hashes the whole file `eval/filing_qa.jsonl`. The Lab 3 runs logged `aac3df378cec`.
- **Quota.** Free Edition counts FMAPI calls in `MODEL_SERVING`: about 3.6 DBU for about 300 calls on 2026-12-04, so a judge call costs about 0.012 DBU.

## Goals / Non-Goals

**Goals:**
- Each failure mode the reviewer named maps to one logged number.
- Citation, refusal and verbatim checks are pure functions without network, shared by Q&A, the explanation, the evaluation and, in Lab 4, the LLM service.
- The new judge measures the same answers as the Lab 3 runs, so the old and new rubrics can be compared question by question.

**Non-Goals:**
- No change to the answer prompts, top-k or the index; the `Sources:` line stays as it is.
- No per-sentence citations and no claim-level decomposition (an LLM splitting the answer into claims). Both were judged too heavy for the gain.
- No online judge in a service: the judge needs a reference answer, which only the evaluation set has (Lab 4 logs only the code-computed checks per request).
- No change to the retrieval relevance rule (overlap with one evidence span).

## Decisions

**1. Judge output: three 1–5 dimensions and two yes/no flags.**

```json
{"correctness": 1-5, "completeness": 1-5, "relevance": 1-5,
 "unsupported_claim": true|false|null, "uses_context": true|false|null,
 "reason": "<one sentence>"}
```

| Dimension | What the judge reads |
| --- | --- |
| correctness | The facts agree with the reference answer. A refusal while the reference has an answer is 1. |
| completeness | Every part of the question that the reference answer covers is stated. |
| relevance | The answer addresses the question asked, not a neighboring topic, even when its facts are true. |
| unsupported_claim | Some claim is not supported by the excerpts. This is the hallucination flag. `null` when there are no excerpts (baseline). |
| uses_context | The answer is built from the excerpts rather than from general knowledge. `null` for the baseline. |

Flags are booleans, not 1–5 scores, because the hand check of 12 answers cannot give a stable 5-level scale for "how much was unsupported". `answer_score` stays defined as (mean correctness − 1) / 4, so it remains comparable with the Lab 3 column. The other dimensions are logged next to it as `judge.completeness_mean` and so on.

The judge no longer reports `hallucinated_source`, because code checks it exactly (Decision 2).

Rejected alternatives:
- A single score with a longer rubric: it cannot separate the failures the reviewer named.
- RAGAS-style claim decomposition: one extra LLM call per claim, several times the quota, and a new dependency.

**2. One pure module for answer checks.**

A new module `rag/answer_checks.py` provides:
- `cited_ids(text)`: the `CHUNK_ID` regex, moved from `explain.py`;
- `is_refusal(text)`: the answer text stripped and compared with the refusal sentence, read from the same place the prompt states it. The sentence is a constant next to the prompt loader, and a test asserts that `answer_rag.md` contains it.
- `longest_shared_run(answer, evidence)`: the longest common run of consecutive lower-cased words, by dynamic programming over word lists (answers are about 100 words long, so this is cheap);
- `check_answer(text, given_ids)`: returns `cited`, `cited_unknown` and `refusal`.

`qa.py` `answer_from_hits` and `explain.py` call `check_answer`, which meets the `filing-qa` requirement. The Lab 4 service will reuse it.

Alternative: keep the regex in `explain.py` and import it from there. Rejected, because the evaluation and the service should not depend on the explanation job.

**3. Code-computed metrics per run.**

Per question, the following are added to `results.json`:
- `cited`, `cited_unknown`, `refusal`, `citation_hit`, `shared_run_words`;
- `retrieval_hit` (`first_relevant_rank is not None`);
- the five judge fields.

`citation_hit` is true when a cited chunk overlaps the evidence span. It reuses the overlap test of `first_relevant_rank` on the cited rows only.

Run metrics, where "answered" means non-refusal answers:

| Metric | Formula |
| --- | --- |
| `citation_valid_rate` | answered with empty `cited_unknown` / answered |
| `cites_any_rate` | answered with ≥ 1 citation / answered |
| `citation_hit_rate` | answered with `citation_hit` / answered with `retrieval_hit` (a citation hit is impossible on a miss) |
| `refusal_rate`, `refusal_rate_on_hit`, `refusal_rate_on_miss` | refusals / questions in each group |
| `hallucination_rate`, `hallucination_rate_on_hit`, `hallucination_rate_on_miss` | `unsupported_claim` true / judged answers in each group |
| `uses_context_rate` | `uses_context` true / answered |
| `shared_run_mean`, `verbatim_rate` | mean `shared_run_words`; share with ≥ 12 shared words |

- The verbatim threshold of 12 words is about two clauses. It is a diagnostic, not a failure: copying an evidence sentence is grounded behavior, and the number shows how much of the score comes from extraction.
- The refusal and hallucination rates on hit and on miss answer the reviewer's "hallucination rate (relevant or not relevant)". A refusal on a miss is correct behavior; a refusal on a hit is a failure of the answer model.
- An empty group is logged as NaN, not 0.

**4. Reference isolation by test, not by a runtime check.**

- A unit test renders `answer_rag` and `answer_no_retrieval` for every evaluation record with real chunks. It asserts that neither the reference answer nor the evidence text occurs in the prompt.
- A second test asserts that the answer templates have no placeholder other than `ticker`, `question` and `context`.

The evidence can still reach the answering model legitimately as part of a retrieved chunk. The test therefore renders with the chunks of another company, so any occurrence would be a leak.

`docs/llm-evaluation.md` states the reading of the reviewer's "reuses the ground truth" note: a leak was checked for and is excluded by construction. The verbatim metric measures copying from the retrieved evidence.

**5. Re-judge mode.**

`make eval MODE=rejudge RUN_ID=<run>`:
1. Read the source run's params and `results.json` through MLflow.
2. Stop if its `index_sha` differs from the current configuration's, or if a result id is missing from the evaluation set.
3. For each row:
   - rebuild the context from `chunk_ids` in the snapshot, in the same order and with the same `format_context`;
   - call the judge;
   - compute the checks of Decision 3.
4. Log a new run named `<source run name>_rejudge`, with:
   - tag `source_run_id`, `run_kind` `rag_rejudge` (or `baseline_rejudge`), `git_commit`;
   - the source run's `top_k` and index params;
   - the new `prompt_sha.judge`, and the source's `prompt_sha.answer_*` copied as params;
   - token, latency and cost metrics for the judge calls only;
   - the source's answer token and latency metrics copied under `source.` so the table stays complete.

Alternative: a full `rag` rerun. That costs about twice the calls, and the answers can differ (the shared endpoint), so the old and new rubrics would not be measured on the same text.

Order of runs, to respect quota:
- day 1: `rag_k5` re-judged (36 calls);
- optionally `baseline_no_retrieval` re-judged the same day (36 calls, together about 0.9 DBU);
- `rag_k3` and `rag_k10` on another day if wanted.

**6. Per-dimension agreement.**

- `eval/hand_scores_dimensions.jsonl` holds one row per answer: `id`, the five fields, `note`, `run` (the re-judge run id) and `scored_by`.
- It is filled by the owner from a review sheet. The implementation generates the sheet as a Markdown file in `.cache/`, which is not committed. The sheet holds the question, the excerpts, the answer and the reference, with the judge's values hidden.
- The same 12 answers as the Lab 3 hand check (one per company) are used, so the old and new agreement can be compared. Adding MSFT-3 makes 13, because it is the known judge error.
- `make eval MODE=agreement RUN_ID=<rejudge run>` detects the file format:
  - the old one-score format keeps its old metrics;
  - the new format logs `judge_agreement.<dim>_exact` and `_within_1` for 1–5 dimensions, `judge_agreement.<flag>_match` for flags, and `judge_agreement_n`.

**7. Chunk-size sweep on the laptop.**

`make eval MODE=chunk-sweep CHUNK_WORDS=200,300,500`:
1. Rebuild the document texts from the snapshot (`document_texts`).
2. For each size, override `index.chunk_words` in a copy of the configuration. `overlap_words` stays 50, which is under half of 200.
3. Re-chunk with `build_chunk_table` and embed with MiniLM on CPU (about 1,000–2,000 chunks, under two minutes).
4. Run `retrieval_rows` for k = 1, 3, 5, 10.
5. Log one run per size, `retrieval_only_chunk<size>`, with `index_sha` of the overridden configuration and `hit_rate_at_k` / `mrr_at_k` for each k.

- The 300-word run reproduces the built index (same `index_sha`). Its k = 5 hit rate must equal 0.861 from Lab 3, which checks the reconstruction itself.
- `rag.yml` is not changed, so the production index is untouched.

**8. Content-only evaluation-set hash.**

- `eval_set_sha` becomes the SHA-256 of the JSON of `[{id, ticker, question, doc_id, evidence, reference_answer}]` sorted by id, with sorted keys.
- The Lab 3 runs keep `aac3df378cec`, the whole-file hash.
- The new runs log the new hash and `eval_set_hash_version` `content-v1`. The change is recorded in design.md 7.5 and in `docs/llm-evaluation.md`, so the reason the two hashes differ is visible.

Alternative: keep the whole-file hash and not edit the review fields. Rejected, because the owner's confirmation should be recorded in the data itself.

**9. Documentation.**

`docs/llm-evaluation.md` (English, like the rest of `docs/`) has these sections:
1. what is evaluated and on which data;
2. the pipeline diagram (question → retrieval → answer → checks → judge → run);
3. each metric with its formula and an example worked from one real question of `rag_k5`;
4. the judge rubric and its known failure modes;
5. the hand check;
6. the run kinds and how to rerun each;
7. how to read `results.json` field by field.

design.md 5.4 keeps a short summary that links to it. 7.2 gets the result tables: per-dimension means of `rag_k5` old versus re-judged, the code metrics, agreement and the chunk sweep.

## Risks / Trade-offs

- **[The new judge is stricter, so `answer_score` drops and looks like a regression]** → `answer_score` is defined on correctness only. The old and new values sit next to each other in 7.2 for the same answers. Any drop is attributed to the rubric, not to the system.
- **[The judge returns malformed JSON more often with a larger schema]** → `parse_judge` accepts the first JSON object. Missing dimensions count as unparsed for that dimension only. `judge_unparsed` is logged. Temperature stays 0.
- **[The refusal sentence drifts if the prompt is edited]** → a test asserts that the prompt contains the constant sentence.
- **[Snapshot rebuilt between the source run and the re-judge]** → `index_sha` check (Decision 5). Within one `index_sha`, the chunk ids and texts are stable, because chunking is deterministic.
- **[Twelve hand-scored answers are too few for per-dimension confidence]** → reported as counts, not only rates, with that limitation stated. The flags are expected to be mostly `false`, so a match rate near 1 says little. The document says so.
- **[A quota cut-off mid-run]** → each re-judge is a separate command and run, about 36 calls each, and the retries of `chat` already handle rate limits. A failed run is simply rerun the next day.

## Migration Plan

- The old runs and their metrics stay in `filing_qa` unchanged; the new runs are added next to them.
- `hallucinated_source_rate` is no longer produced. It is replaced by `citation_valid_rate` (code) and `hallucination_rate` (judge), and the README and design.md tables are updated accordingly.
- Rollback: the previous `judge.md` is in git and in every old run's artifacts. Reverting the commit restores the old rubric.
