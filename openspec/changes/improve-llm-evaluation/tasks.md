# Tasks

## 1. Branch and Lab 3 tails

- [x] 1.1 Create the branch `improve-llm-evaluation` from `main` and commit the archive of `add-filing-qa` (`openspec/changes/archive/2026-12-07-add-filing-qa/`, the new main specs `openspec/specs/filing-qa`, `filing-retrieval`, `llm-evaluation`). Verify that `openspec list --specs` shows six specs and `openspec validate --specs` passes.
- [ ] 1.2 In `eval/filing_qa.jsonl`, set `reviewed` to `"edited by Claude Code; checked by the owner"`. In `eval/hand_scores.jsonl`, set `scored_by` to `"Claude Code with the judge rubric; checked by the owner"`. Replace the sentence "The hand scores were made by the assistant … to be confirmed by the author" in design.md 7.2. Verify with `grep -r "owner check pending" eval docs`, which must return nothing.

## 2. Content-only evaluation-set hash

- [x] 2.1 Change `rag/evalset.py` `eval_set_sha` to hash only `id`, `ticker`, `question`, `doc_id`, `evidence` and `reference_answer` (design Decision 8). Log `eval_set_hash_version` `content-v1` in `log_run`. Add a test that editing `reviewed` keeps the hash and editing `question` changes it. Verify that `make test` passes.

## 3. Answer checks shared by Q&A, explanation and evaluation

- [x] 3.1 Create `rag/answer_checks.py` with `cited_ids`, `is_refusal`, `longest_shared_run` and `check_answer` (design Decision 2). Move the `CHUNK_ID` regex there from `explain.py`. Add tests for:
  - ids cited inside the `Sources:` line and inline;
  - an unknown id;
  - the exact refusal sentence, with surrounding whitespace, versus a longer reply that contains it;
  - a 12-word shared run;
  - that `answer_rag.md` contains the refusal sentence.

  Verify that `make test` passes.
- [x] 3.2 Use `check_answer` in `qa.py` `answer_from_hits` and `answer_without_retrieval` (return `cited`, `cited_unknown`, `refusal`), print them in `make ask`, and switch `explain.py` to the shared function. Verify that `make test` passes and that `make ask TICKER=JNJ QUESTION="..."` prints the cited and unknown ids. This costs 1 LLM call.

## 4. Reference isolation

- [x] 4.1 Add tests (design Decision 4):
  - render `answer_rag` (with chunks of a different company) and `answer_no_retrieval` for every record of `eval/filing_qa.jsonl`, and assert that neither the reference answer nor the evidence occurs in the prompt;
  - assert that the answer templates use only the placeholders `ticker`, `question` and `context`.

  Verify that `make test` passes.

## 5. Multi-dimension judge

- [x] 5.1 Rewrite `prompts/judge.md` with the dimensions of design Decision 1:
  - correctness, completeness and relevance, 1–5 each;
  - `unsupported_claim` and `uses_context`, `null` without excerpts;
  - the refusal rule;
  - one JSON object as output.

  Verify that `make test` passes, since the prompt-hash test still loads it.
- [x] 5.2 Change `parse_judge` to return all five dimensions and the reason, with a missing or out-of-range dimension recorded as `None` for that dimension only. Add tests: a full reply, a reply wrapped in text, a reply with one bad dimension, and baseline `null` flags. Verify that `make test` passes.
- [x] 5.3 Compute the per-question fields and run metrics of design Decision 3 in `answer_and_judge`:
  - per question: `retrieval_hit`, `citation_hit`, `shared_run_words` and the judge fields;
  - per run: the citation, refusal, hallucination (overall, on hit, on miss), `uses_context` and verbatim rates; per-dimension means; `answer_score` from correctness.

  An empty group is NaN. Drop `hallucinated_source_rate`. Add tests on a hand-built three-question table with a hit, a miss and a refusal, and check every rate against hand-computed values. Verify that `make test` passes.

## 6. Re-judge mode and runs

- [x] 6.1 Implement `MODE=rejudge RUN_ID=<run>` in `evaluate.py` and the `Makefile` (design Decision 5):
  - load the source params and `results.json`;
  - check `index_sha` and the ids;
  - rebuild the context from `chunk_ids`;
  - judge the answers;
  - log a `<name>_rejudge` run with `source_run_id`, the source answer metrics under `source.`, and only the judge calls in tokens and cost.

  Add tests, with MLflow and the client stubbed, that a mismatched `index_sha` stops with both hashes in the message and that the rebuilt context equals `format_context` of the same chunks. Verify that `make test` passes.
- [x] 6.2 Run `make eval MODE=rejudge RUN_ID=b7ddea96d752442eac950606abe5c624` (`rag_k5`, 36 judge calls, about 0.4 DBU). Verify that the run appears in **Experiments → `filing_qa`** with `source_run_id`, the new `prompt_sha.judge`, per-dimension means and the code metrics, and record its id here. Run `rag_k5_rejudge`: `1a7dfb01586049a692114a0df2bd6689`.
- [x] 6.3 Optional, the same day if quota allows: re-judge `baseline_no_retrieval`, 36 calls. Verify that its `unsupported_claim` and `uses_context` are not applicable, not counted as failures.
- [x] 6.4 Optional, on another day: re-judge `rag_k3` and `rag_k10`, 72 calls. Verify that the three re-judged runs give one table of dimensions by k.

## 7. Per-dimension hand check

- [x] 7.1 Add a command that writes a review sheet for the 12 Lab 3 hand-check answers plus MSFT-3 from the re-judge run to `.cache/rag/review_sheet.md`. The sheet shows the question, the excerpts, the answer and the reference, with the judge hidden. Verify that the file lists 13 answers and contains no judge values.
- [ ] 7.2 The owner fills in `eval/hand_scores_dimensions.jsonl`: `id`, the five dimensions, `note`, `run`, `scored_by`. Verify that every row has all fields and its id is in the re-judge run.
- [ ] 7.3 Extend `MODE=agreement` to the new format (design Decision 6): exact and within-one agreement for each 1–5 dimension, match rate for each flag, and `judge_agreement_n`. The old format keeps working. Add tests for both formats, then run it on the re-judge run. Verify that the metrics appear on that run.

## 8. Chunk-size sweep

- [x] 8.1 Implement `MODE=chunk-sweep CHUNK_WORDS=200,300,500` (design Decision 7): rebuild the documents from the snapshot, re-chunk and embed locally per size, retrieval for k = 1, 3, 5, 10, and one run per size with its `index_sha`. Add a test that two chunk sizes give distinct `index_sha` and that re-chunking a fixture document at the built size reproduces its chunk offsets. Verify that `make test` passes.
- [x] 8.2 Run the sweep. It makes no LLM calls and uses no Databricks compute. Verify three runs with distinct `index_sha`, and that the 300-word run gives hit rate at 5 = 0.861 (the Lab 3 `retrieval_only_k5`).

## 9. Documentation and results

- [x] 9.1 Write `docs/llm-evaluation.md` (design Decision 9):
  - the pipeline diagram;
  - every metric with its formula and an example worked from one `rag_k5` question;
  - the judge rubric and its limits;
  - the hand check;
  - the run kinds with their commands;
  - the `results.json` fields;
  - the reading of the reviewer's notes, including that the reference answer never reaches the answering model.

  Verify that every command in it runs as written and every metric name matches a logged metric.
- [ ] 9.2 Update design.md:
  - 5.4: a short summary and a link to `docs/llm-evaluation.md`;
  - 7.2: `rag_k5` old versus re-judged by dimension, the code metrics, per-dimension agreement and the chunk-size table, with the content-only hash note;
  - 7.5: a changelog row.

  Verify that the numbers equal the MLflow runs.
- [x] 9.3 Update the README filing Q&A section (the new `make eval` modes, a short results table, a link to `docs/llm-evaluation.md`) and the scorecard row "LLM component evaluated". Re-render the figures with `scripts/render_filing_qa_figures.py` if the run list changed. Verify that the links resolve.

## 10. Integration

- [ ] 10.1 Run `make lint format-check test` and `openspec validate improve-llm-evaluation --strict`. Open a PR without Claude attribution. Verify that CI is green.

## Workflow follow-up

- Archive `improve-llm-evaluation` after the PR is merged.
- The Lab 4 LLM service reuses `rag/answer_checks.py` for per-request metrics (change `serve-on-minikube` / `monitor-drift`).
