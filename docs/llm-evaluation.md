# How the filing Q&A is evaluated

This document describes the evaluation of the filing Q&A (Lab 3, revised after the Lab 3 review): the data, the steps, every logged metric with its formula and a worked example, the judge, the hand check, the run kinds and the per-question results table. The results are in [design.md 7.2](design.md#72-experiment-results).

Code: [rag/evaluate.py](../src/mlops_longterm_stock_prediction/rag/evaluate.py) (steps and metrics), [rag/answer_checks.py](../src/mlops_longterm_stock_prediction/rag/answer_checks.py) (citation, refusal and verbatim checks), [prompts/judge.md](../src/mlops_longterm_stock_prediction/prompts/judge.md) (the judge rubric). MLflow experiment: **Experiments** → `filing_qa`.

## 1. What is evaluated, on which data

- **System:** retrieval over the latest 10-K of 12 companies (Items 1A and 7, 1,249 chunks of 300 words), then an answer by Llama 3.3 70B from the top-k chunks with the prompt [answer_rag.md](../src/mlops_longterm_stock_prediction/prompts/answer_rag.md). The baseline answers the same questions without retrieval ([answer_no_retrieval.md](../src/mlops_longterm_stock_prediction/prompts/answer_no_retrieval.md)).
- **Evaluation set:** [eval/filing_qa.jsonl](../eval/filing_qa.jsonl), 36 questions, 3 per company. Each record has:
  - `question`, written so that it names neither the company nor its ticker and shares no five consecutive words with the evidence (a CI test checks this);
  - `doc_id` and `evidence`: the passage of the 10-K that answers it;
  - `reference_answer`: the answer written from the evidence.
- **Evaluation-set hash:** `eval_set_sha` is the SHA-256 of the JSON of `{id, ticker, question, doc_id, evidence, reference_answer}` per record, sorted by id. Review metadata (`generated_by`, `reviewed`) is not hashed, so recording who checked a question does not change it. Runs log `eval_set_hash_version` `content-v1`. The Lab 3 runs (2026-12-04) hashed the whole file and logged `aac3df378cec`; the same 36 questions give `806564f568fe` under `content-v1`.

## 2. Pipeline

```mermaid
flowchart LR
    Q[question + ticker] --> R[retrieval: top-k chunks of that company]
    R --> A[answer model: answer_rag.md]
    R -. chunk spans .-> RM[retrieval metrics: hit rate, MRR]
    A --> C[code checks: citations, refusal, verbatim]
    A --> J[judge: judge.md + reference answer]
    R -. excerpts .-> J
    C --> M[run metrics]
    J --> M
    RM --> M
    M --> F[(MLflow run: params, metrics, prompts, results.json)]
```

The evidence span is found in the document rebuilt from the index snapshot (`locate_evidence`). The reference answer goes only into the judge prompt (section 7).

## 3. Metrics

All metrics below are logged on every `rag` and re-judge run. The baseline logs the same names; those that need retrieval are NaN there. "Answered" means the answer is not a refusal. A rate over an empty group is NaN, not 0.

The worked example is **AAPL-1** of `rag_k5_rejudge` (run `1a7dfb01586049a692114a0df2bd6689`):

> **Question:** Why did the hardware gross margin rise last year, and what partly held it back?
> **Evidence:** Products gross margin and gross margin percentage increased during 2026 compared to 2025 primarily due to product mix and tariff refunds, partially offset by higher costs, including memory.
> **Answer:** The Products gross margin increased during 2026 compared to 2025 primarily due to product mix and tariff refunds. However, this increase was partially offset by higher costs, including memory.
> Sources: [AAPL-2026-7-005]
>
> Chunks given: `AAPL-2026-7-005` (rank 1, overlaps the evidence) and four others.

### 3.1 Retrieval

| Metric | Formula | AAPL-1 |
| --- | --- | --- |
| `first_relevant_rank` (per question) | rank of the first chunk of `doc_id` whose span `[start_char, end_char)` overlaps the evidence span; none if no chunk in the top k does | 1 |
| `hit_rate_at_k` | questions with `first_relevant_rank` ≤ k / questions | counts 1 |
| `mrr_at_k` | mean of 1 / `first_relevant_rank`, 0 when it is above k or none | adds 1 / 1 |
| `retrieval_hit` (per question) | `first_relevant_rank` is not none | true |

### 3.2 Computed by code from the answer text

| Metric | Formula | AAPL-1 |
| --- | --- | --- |
| `cited` (per question) | chunk ids in square brackets in the answer, regex `[A-Z]+-\d{4}-[0-9A-Z]+-\d{3}` | `[AAPL-2026-7-005]` |
| `cited_unknown` (per question) | cited ids that were not among the chunks given | `[]` |
| `refusal` (per question) | the stripped answer equals "The filing excerpts do not cover this." exactly; the sentence followed by a `Sources:` line counts as answered (MSFT-1 at k = 10) | false |
| `citation_hit` (per question) | a cited chunk overlaps the evidence span (the overlap test of `first_relevant_rank` on the cited chunks only) | true |
| `shared_run_words` (per question) | longest run of consecutive lower-cased words shared by the answer and the evidence | 14 ("increased during 2026 compared to 2025 primarily due to product mix and tariff refunds") |
| `citation_valid_rate` | answered with empty `cited_unknown` / answered | counts 1 |
| `cites_any_rate` | answered with ≥ 1 cited id / answered | counts 1 |
| `citation_hit_rate` | answered with `citation_hit` / answered with `retrieval_hit` (a citation hit is impossible on a miss) | counts 1 |
| `refusal_rate`, `refusal_rate_on_hit`, `refusal_rate_on_miss` | refusals / questions, overall and among questions with and without `retrieval_hit` | counts 0 in overall and on hit |
| `shared_run_mean` | mean `shared_run_words` over answered | adds 14 |
| `verbatim_rate` | answered with `shared_run_words` ≥ 12 / answered | counts 1 |

- A refusal on a miss is the instructed behavior; a refusal on a hit is a failure of the answer model.
- The verbatim threshold of 12 words is about two clauses. It is a diagnostic, not a failure: copying an evidence sentence is grounded behavior. The number shows how much of the score comes from extraction.

### 3.3 From the judge

| Metric | Formula | AAPL-1 |
| --- | --- | --- |
| `correctness`, `completeness`, `relevance` (per question) | judge scores 1–5 (section 4) | 5, 5, 5 |
| `unsupported_claim`, `uses_context` (per question) | judge flags; null without excerpts | false, true |
| `judge.correctness_mean`, `judge.completeness_mean`, `judge.relevance_mean` | mean over parsed answers | adds 5 |
| `answer_score` | (`judge.correctness_mean` − 1) / 4, so 0–1; comparable with the Lab 3 `answer_score`, which used the single score | – |
| `hallucination_rate`, `hallucination_rate_on_hit`, `hallucination_rate_on_miss` | answers with `unsupported_claim` true / answers with a non-null `unsupported_claim`, overall and by `retrieval_hit` | counts 0 |
| `uses_context_rate` | answered with `uses_context` true / answered with a non-null `uses_context` | counts 1 |
| `judge_refusal_overrides` | refusals whose correctness or completeness the judge scored above 1 although the reference has an answer; code sets both to 1 | 0 |
| `judge_unparsed` | answers with any 1–5 dimension missing or out of range | 0 |

### 3.4 Cost and latency

`answer.*` and `judge.*`: calls, tokens in and out (as the API reports them), per-request averages, latency p50 / p95 and of the first call, retries. `cost_actual_usd` is 0 on Free Edition; `cost_list_price_usd` uses the pay-per-token prices in [rag.yml](../src/mlops_longterm_stock_prediction/configs/rag.yml). A re-judge run counts only its judge calls; the source run's metrics are copied under `source.`.

## 4. The judge

- **Model:** Qwen3-Next 80B (`databricks-qwen3-next-80b-a3b-instruct`), a different model from the one that answers; temperature 0.
- **Input:** the question, the reference answer, the excerpts the answer was given (empty for the baseline) and the answer.
- **Output:** one JSON object, parsed by `parse_judge`. The first `{...}` in the reply is read; a missing or invalid dimension is None for that dimension only.

| Dimension | What the judge reads |
| --- | --- |
| correctness, 1–5 | The facts agree with the reference answer. A refusal while the reference has an answer is 1. |
| completeness, 1–5 | Every part of the question that the reference covers is stated. A refusal is 1. |
| relevance, 1–5 | The answer addresses the question asked, not a neighboring topic, even when its facts are true. |
| unsupported_claim | Some claim is not supported by the excerpts: the hallucination flag. False for a refusal, null without excerpts. |
| uses_context | The answer is built from the excerpts, not from general knowledge. False for a refusal, null without excerpts. |

- A refusal gets correctness and completeness 1 from code whenever the reference has an answer, and `judge_refusal_overrides` counts the corrections. The first `rag_k10` re-judge showed why: the judge scored the MSFT-3 refusal 5 (run `36c28e5b83904d9495cbd8761fb12619`, tagged `superseded_by`).
- Without excerpts (baseline), the flags are set to not applicable by code (`judge_fields`), whatever the judge replies. The first baseline re-judge showed why: told to return null, the judge still flagged 17 of 36 baseline answers with an unsupported claim (run `b76318936fc34ba1a3dc28bc2d85c351`, tagged `superseded_by`).
- The judge ignores the `Sources:` line; citations are checked by code (3.2), which is exact where a model is not.
- The flags are yes/no rather than 1–5, because 12–13 hand-checked answers cannot calibrate five levels of "how much was unsupported".
- **Known limits:**
  - MSFT-3 of `rag_k5`: the answer says the company can drop support for an older product, the reference says it may not. The Lab 3 rubric gave it 4; this one gives correctness 5 and no unsupported claim. The judge reads "the excerpts mention unsupported software" as support for the conclusion. One known false pass in 36 answers.
  - On these answers the judge gives the maximum to almost every non-refusal, so the means separate refusals from answers more than good answers from slightly worse ones. Completeness is the dimension that moves (WMT-2: 4, for adding a segment the question did not ask about).
  - Claim-level decomposition (one LLM call per claim) was rejected as too costly for the Free Edition quota.

## 5. The hand check

- **Sample:** the 12 answers of the Lab 3 hand check (one per company) plus MSFT-3, the known judge error, from `rag_k5_rejudge`.
- **Review sheet:** `make eval MODE=review-sheet RUN_ID=<re-judge run>` writes `.cache/rag/review_sheet.md` (not committed): question, reference answer, answer and the excerpts, with the judge hidden.
- **Scores:** `eval/hand_scores_dimensions.jsonl`, one row per answer: `id`, the five dimensions, `note`, `run`, `scored_by`.
- **Agreement:** `make eval MODE=agreement RUN_ID=<re-judge run> HAND_SCORES=eval/hand_scores_dimensions.jsonl` logs on that run:
  - `judge_agreement.<dim>_exact` and `judge_agreement.<dim>_within_1` for correctness, completeness and relevance;
  - `judge_agreement.<flag>_match` for `unsupported_claim` and `uses_context`;
  - `judge_agreement.<dim>_n`, the pairs per dimension, and `judge_agreement_n`, the hand-scored answers found in the run.

  The Lab 3 one-score file `eval/hand_scores.jsonl` still works with the same command and logs `judge_agreement_exact` and `judge_agreement_within_1`.
- **Result** on `rag_k5_rejudge`: 12 of 13 agree on every dimension; the one disagreement is MSFT-3 (section 4). Table: [design.md 7.2](design.md#72-experiment-results). The scores were made by Claude Code, not blind to the judge, with the scoring delegated by the owner (`scored_by` in the file).
- **Limits:** 13 pairs give counts, not confident rates. The flags are expected to be mostly false, so a match rate near 1 says little on its own; a mismatch on one answer is what to read.

## 6. Run kinds

| Run name | `run_kind` | Command | LLM calls |
| --- | --- | --- | --- |
| `baseline_no_retrieval` | `baseline_no_retrieval` | `make eval MODE=baseline` | 36 answers + 36 judge |
| `retrieval_only_k{1,3,5,10}` | `retrieval_only` | `make eval MODE=retrieval` | 0 |
| `rag_k{3,5,10}` | `rag` | `make eval MODE=rag` (or `K=5`) | 36 + 36 per k |
| `<source>_rejudge` | `rag_rejudge` / `baseline_rejudge` | `make eval MODE=rejudge RUN_ID=<run>` | 36 judge |
| `retrieval_only_chunk{200,300,500}` | `retrieval_only_chunk_sweep` | `make eval MODE=chunk-sweep CHUNK_WORDS=200,300,500` | 0 |
| (adds metrics to an existing run) | – | `make eval MODE=agreement RUN_ID=<run> HAND_SCORES=<file>` | 0 |
| (writes `.cache/rag/review_sheet.md`) | – | `make eval MODE=review-sheet RUN_ID=<run>` | 0 |

- **Re-judge** reads the source run's params and `results.json`. It stops if the source `index_sha` differs from the current configuration (the message names both hashes) or if a result id is not in the evaluation set. It rebuilds each answer's context from its `chunk_ids` in the snapshot, in the same order, so the judge sees exactly what the answer model saw. The answers stay the same, and only the measurement changes. The run carries the tag `source_run_id`, the source's `top_k`, index params and `prompt_sha.answer_*`, and the new `prompt_sha.judge`.
- **Chunk sweep** rebuilds the 24 documents from the snapshot, re-chunks them per size (`overlap_words` stays 50) and embeds them with MiniLM on the laptop. It then logs `hit_rate_at_k` and `mrr_at_k` for k = 1, 3, 5, 10 with the `index_sha` of the overridden settings. `rag.yml` and the built index are not changed. The 300-word run reproduces the built index: same `index_sha` and the same hit rate as `retrieval_only_k5`.

## 7. The reviewer's notes, and how they are answered

| Note from the Lab 3 review | Answer |
| --- | --- |
| The model ignores the chunks | `uses_context` (judge) and `cites_any_rate` (code) |
| It uses the right information but does not answer the question | `relevance` |
| It leaves out details | `completeness` |
| It makes claims the chunks do not support | `unsupported_claim` → `hallucination_rate`, split on hit / miss |
| Hallucination rate, relevant or not relevant | `hallucination_rate_on_hit`, `hallucination_rate_on_miss`, and the same for refusals |
| Citation coverage: does the answer cite the right context | `citation_hit_rate`, `citation_valid_rate` |
| The model reuses the ground truth | The reference answer and the evidence never reach the answering model. The answer templates have only the placeholders `ticker`, `question` and `context`; a test renders them for all 36 records with another company's chunks and asserts that neither the reference nor the evidence occurs ([test_rag_reference_isolation.py](../tests/test_rag_reference_isolation.py)). Copying from the *retrieved* evidence is legitimate and is measured by `shared_run_words` / `verbatim_rate`. |

## 8. `results.json` field by field

Every `rag`, baseline and re-judge run logs this table (**Artifacts** → `results.json` in the run, or `mlflow.load_table("results.json", run_ids=[...])`).

| Field | Meaning |
| --- | --- |
| `id` | question id in the evaluation set |
| `first_relevant_rank` | see 3.1; empty on a miss; absent in the baseline |
| `retrieved` | chunk ids of the top k, in rank order |
| `answer` | the answer text as returned |
| `chunk_ids` | chunk ids placed in the answer prompt, in order (empty for the baseline) |
| `cited`, `cited_unknown`, `refusal` | see 3.2 |
| `retrieval_hit`, `citation_hit` | see 3.1 and 3.2; empty for the baseline |
| `shared_run_words` | see 3.2 |
| `correctness`, `completeness`, `relevance` | judge scores, empty if unparsed |
| `unsupported_claim`, `uses_context` | judge flags, empty when not applicable |
| `judge_refusal_override` | true when code set a refusal's correctness and completeness to 1 |
| `judge_reason`, `judge_raw` | the judge's one-sentence reason and its raw reply |
| `answer_latency_s`, `judge_latency_s` | latency of the answer and judge calls (a re-judge copies the answer latency from its source) |

Lab 3 runs (2026-12-04) have the older fields `judge_score` and `hallucinated_source` instead of the five judge fields and the code checks.
