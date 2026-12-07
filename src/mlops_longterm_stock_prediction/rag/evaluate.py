import argparse
import copy
import json
import math
import re
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from mlops_longterm_stock_prediction.rag.answer_checks import (
    check_answer,
    longest_shared_run,
)
from mlops_longterm_stock_prediction.rag.config import index_sha, load_rag_config
from mlops_longterm_stock_prediction.rag.embedding import embed
from mlops_longterm_stock_prediction.rag.evalset import (
    EVAL_SET,
    EVAL_SET_HASH_VERSION,
    document_texts,
    eval_set_sha,
    load_eval_set,
    locate_evidence,
)
from mlops_longterm_stock_prediction.rag.index import (
    LOCAL_SNAPSHOT,
    build_chunk_table,
    check_index_sha,
    download_snapshot,
)
from mlops_longterm_stock_prediction.rag.llm import LLMResponse, chat, make_client
from mlops_longterm_stock_prediction.rag.prompts import render
from mlops_longterm_stock_prediction.rag.qa import (
    Retriever,
    answer_from_hits,
    answer_without_retrieval,
    format_context,
)
from mlops_longterm_stock_prediction.rag.tracking import (
    git_commit,
    log_prompts,
    run_params,
    start_experiment,
)

RUN_KINDS = {
    "baseline": "baseline_no_retrieval",
    "retrieval": "retrieval_only",
    "rag": "rag",
}
REJUDGE_KINDS = {"rag": "rag_rejudge", "baseline_no_retrieval": "baseline_rejudge"}
SWEEP_K = {"retrieval": [1, 3, 5, 10], "rag": [3, 5, 10]}
CHUNK_SWEEP_K = [1, 3, 5, 10]
MAX_SCORE = 5
SCORES = ("correctness", "completeness", "relevance")
FLAGS = ("unsupported_claim", "uses_context")
VERBATIM_WORDS = 12
HAND_SCORES = Path("eval/hand_scores.jsonl")
HAND_SCORES_DIMENSIONS = Path("eval/hand_scores_dimensions.jsonl")
JUDGE_ERROR_IDS = ["MSFT-3"]
REVIEW_SHEET = LOCAL_SNAPSHOT.parent / "review_sheet.md"


def first_relevant_rank(
    hits: pd.DataFrame, doc_id: str, span: tuple[int, int]
) -> int | None:
    start, end = span
    relevant = (
        (hits["doc_id"] == doc_id)
        & (hits["start_char"] < end)
        & (hits["end_char"] > start)
    )
    ranks = hits.loc[relevant, "rank"]
    return int(ranks.min()) if len(ranks) else None


def hit_rate_at_k(first_ranks: list[int | None], k: int) -> float:
    return float(np.mean([r is not None and r <= k for r in first_ranks]))


def mrr_at_k(first_ranks: list[int | None], k: int) -> float:
    return float(
        np.mean([1 / r if r is not None and r <= k else 0.0 for r in first_ranks])
    )


def _score(value) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    if value != int(value) or not 1 <= value <= MAX_SCORE:
        return None
    return int(value)


def _flag(value) -> bool | None:
    return value if isinstance(value, bool) else None


# A missing or invalid dimension is None for that dimension only, so one bad field
# does not discard the rest of the verdict.
def parse_judge(text: str) -> dict:
    verdict: dict = {}
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                verdict = parsed
        except ValueError:
            pass
    return {
        **{d: _score(verdict.get(d)) for d in SCORES},
        **{f: _flag(verdict.get(f)) for f in FLAGS},
        "reason": str(verdict.get("reason", "")),
    }


def latency_percentiles(latencies: list[float]) -> dict:
    return {
        "p50": float(np.percentile(latencies, 50)),
        "p95": float(np.percentile(latencies, 95)),
    }


def list_price_usd(responses: list[LLMResponse], prices: dict) -> float:
    total = 0.0
    for response in responses:
        price = prices[response.model]
        total += response.prompt_tokens * price["input"] / 1e6
        total += response.completion_tokens * price["output"] / 1e6
    return total


def call_metrics(prefix: str, responses: list[LLMResponse]) -> dict:
    if not responses:
        return {}
    tokens_in = sum(r.prompt_tokens for r in responses)
    tokens_out = sum(r.completion_tokens for r in responses)
    latency = latency_percentiles([r.latency_s for r in responses])
    return {
        f"{prefix}.calls": len(responses),
        f"{prefix}.tokens_in": tokens_in,
        f"{prefix}.tokens_out": tokens_out,
        f"{prefix}.tokens_in_per_request": tokens_in / len(responses),
        f"{prefix}.tokens_out_per_request": tokens_out / len(responses),
        f"{prefix}.latency_p50_s": latency["p50"],
        f"{prefix}.latency_p95_s": latency["p95"],
        f"{prefix}.latency_first_call_s": responses[0].latency_s,
        f"{prefix}.retries": sum(r.attempts - 1 for r in responses),
    }


def judge(client, record: dict, answer: str, context: str, llm: dict) -> LLMResponse:
    prompt = render(
        "judge",
        question=record["question"],
        reference_answer=record["reference_answer"],
        context=context,
        answer=answer,
    )
    return chat(client, prompt, llm["judge_model"], llm)


def code_checks(
    record: dict,
    answer: str,
    chunk_ids: list[str],
    hits: pd.DataFrame | None,
    span: tuple[int, int],
) -> dict:
    checks = check_answer(answer, chunk_ids)
    if hits is None:
        retrieval_hit = citation_hit = None
    else:
        retrieval_hit = first_relevant_rank(hits, record["doc_id"], span) is not None
        cited_hits = hits[hits["chunk_id"].isin(checks["cited"])]
        citation_hit = (
            first_relevant_rank(cited_hits, record["doc_id"], span) is not None
        )
    return {
        **checks,
        "retrieval_hit": retrieval_hit,
        "citation_hit": citation_hit,
        "shared_run_words": longest_shared_run(answer, record["evidence"]),
    }


# The judge does not reliably apply two rubric rules (the first baseline re-judge
# flagged 17 of 36 answers without excerpts; rag_k10 MSFT-3 scored a refusal 5), so
# both are enforced here and every refusal override is counted.
def judge_fields(
    parsed: dict, has_excerpts: bool, refusal: bool = False, reference: str = ""
) -> dict:
    fields = dict(parsed)
    if not has_excerpts:
        fields |= dict.fromkeys(FLAGS)
    override = (
        refusal
        and bool(reference.strip())
        and (fields["correctness"] != 1 or fields["completeness"] != 1)
    )
    if override:
        fields |= {"correctness": 1, "completeness": 1}
    return fields | {"judge_refusal_override": override}


def score_answer(
    client, record: dict, answer: str, chunk_ids, hits, span, llm: dict
) -> tuple[dict, LLMResponse]:
    context = "" if hits is None else format_context(hits)
    verdict = judge(client, record, answer, context, llm)
    checks = code_checks(record, answer, list(chunk_ids), hits, span)
    parsed = judge_fields(
        parse_judge(verdict.text),
        has_excerpts=hits is not None,
        refusal=checks["refusal"],
        reference=record["reference_answer"],
    )
    row = {
        "id": record["id"],
        "answer": answer,
        "chunk_ids": list(chunk_ids),
        **checks,
        **{d: parsed[d] for d in (*SCORES, *FLAGS)},
        "judge_refusal_override": parsed["judge_refusal_override"],
        "judge_reason": parsed["reason"],
        "judge_raw": verdict.text,
        "judge_latency_s": verdict.latency_s,
    }
    print(
        f"{record['id']}: " + ", ".join(f"{d} {parsed[d]}" for d in (*SCORES, *FLAGS))
    )
    return row, verdict


def _rate(values) -> float:
    values = list(values)
    return float(np.mean(values)) if values else math.nan


# "Answered" means not a refusal. An empty group gives NaN, not 0, so a run without
# retrieval misses does not report a perfect rate on misses.
def answer_metrics(rows: list[dict]) -> dict:
    answered = [r for r in rows if not r["refusal"]]
    on_hit = [r for r in rows if r["retrieval_hit"] is True]
    on_miss = [r for r in rows if r["retrieval_hit"] is False]
    metrics = {
        "citation_valid_rate": _rate(not r["cited_unknown"] for r in answered),
        "cites_any_rate": _rate(bool(r["cited"]) for r in answered),
        "citation_hit_rate": _rate(
            bool(r["citation_hit"]) for r in answered if r["retrieval_hit"] is True
        ),
        "uses_context_rate": _rate(
            r["uses_context"] for r in answered if r["uses_context"] is not None
        ),
        "shared_run_mean": _rate(r["shared_run_words"] for r in answered),
        "verbatim_rate": _rate(
            r["shared_run_words"] >= VERBATIM_WORDS for r in answered
        ),
    }
    for suffix, group in (("", rows), ("_on_hit", on_hit), ("_on_miss", on_miss)):
        metrics[f"refusal_rate{suffix}"] = _rate(r["refusal"] for r in group)
        metrics[f"hallucination_rate{suffix}"] = _rate(
            r["unsupported_claim"] for r in group if r["unsupported_claim"] is not None
        )
    for dim in SCORES:
        metrics[f"judge.{dim}_mean"] = _rate(r[dim] for r in rows if r[dim] is not None)
    metrics["answer_score"] = (metrics["judge.correctness_mean"] - 1) / (MAX_SCORE - 1)
    metrics["judge_refusal_overrides"] = sum(
        bool(r.get("judge_refusal_override")) for r in rows
    )
    metrics["judge_unparsed"] = sum(any(r[d] is None for d in SCORES) for r in rows)
    return metrics


def answer_and_judge(
    client, records, hits_per_record, spans, config
) -> tuple[list[dict], dict]:
    llm = config["llm"]
    rows, answers, judgements = [], [], []
    for record, hits, span in zip(records, hits_per_record, spans, strict=True):
        if hits is None:
            result = answer_without_retrieval(
                client, record["question"], record["ticker"], config
            )
        else:
            result = answer_from_hits(
                client, record["question"], record["ticker"], hits, config
            )
        row, verdict = score_answer(
            client, record, result["answer"], result["chunk_ids"], hits, span, llm
        )
        rows.append(row | {"answer_latency_s": result["response"].latency_s})
        answers.append(result["response"])
        judgements.append(verdict)
    metrics = {
        **answer_metrics(rows),
        **call_metrics("answer", answers),
        **call_metrics("judge", judgements),
        "cost_actual_usd": 0.0,
        "cost_list_price_usd": list_price_usd(
            answers + judgements, llm["prices_usd_per_million_tokens"]
        ),
    }
    return rows, {
        **metrics,
        "answer.model_id": answers[0].model_id,
        "judge.model_id": judgements[0].model_id,
    }


def evidence_spans(records, documents) -> list[tuple[int, int]]:
    spans = []
    for record in records:
        span = locate_evidence(record["evidence"], documents[record["doc_id"]])
        if span is None:
            raise ValueError(
                f"{record['id']}: evidence not found in {record['doc_id']}"
            )
        spans.append(span)
    return spans


def retrieval_rows(records, hits_per_record, documents) -> tuple[list[dict], list]:
    rows, first_ranks = [], []
    spans = evidence_spans(records, documents)
    for record, hits, span in zip(records, hits_per_record, spans, strict=True):
        rank = first_relevant_rank(hits, record["doc_id"], span)
        first_ranks.append(rank)
        rows.append(
            {
                "id": record["id"],
                "first_relevant_rank": rank,
                "retrieved": hits["chunk_id"].tolist(),
            }
        )
    return rows, first_ranks


def eval_set_params(n_records: int) -> dict:
    return {
        "eval_set_sha": eval_set_sha()[:12],
        "eval_set_hash_version": EVAL_SET_HASH_VERSION,
        "eval_set_records": n_records,
    }


def log_run(mode, k, config, chunks, metrics, rows, prompts, model_ids):
    llm = config["llm"]
    with mlflow.start_run(run_name=f"{RUN_KINDS[mode]}" + (f"_k{k}" if k else "")):
        mlflow.set_tags(
            {"run_kind": RUN_KINDS[mode], "git_commit": git_commit(), **model_ids}
        )
        params = {
            **run_params(config, chunks),
            "top_k": k if k else "none",
            **eval_set_params(len(rows)),
        }
        if mode != "retrieval":
            params |= {
                "llm.answer_model": llm["answer_model"],
                "llm.judge_model": llm["judge_model"],
            }
        mlflow.log_params(params)
        log_prompts(prompts)
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(EVAL_SET), artifact_path="eval")
        mlflow.log_table(pd.DataFrame(rows), "results.json")
        return mlflow.active_run().info.run_id


def evaluate(mode: str, ks: list[int], snapshot: str | None) -> None:
    config = load_rag_config()
    records = load_eval_set()
    chunks = download_snapshot(snapshot)
    documents = document_texts(chunks)
    start_experiment()
    client = make_client(config["llm"]["base_url"]) if mode != "retrieval" else None

    if mode == "baseline":
        rows, metrics = answer_and_judge(
            client,
            records,
            [None] * len(records),
            evidence_spans(records, documents),
            config,
        )
        model_ids = {k: metrics.pop(k) for k in ("answer.model_id", "judge.model_id")}
        run_id = log_run(
            mode,
            None,
            config,
            chunks,
            metrics,
            rows,
            ["answer_no_retrieval", "judge"],
            model_ids,
        )
        print(f"{RUN_KINDS[mode]}: {metrics} run {run_id}")
        return

    retriever = Retriever(chunks, config)
    for k in ks:
        hits = retriever.retrieve_many(
            [r["question"] for r in records], [r["ticker"] for r in records], k
        )
        rows, first_ranks = retrieval_rows(records, hits, documents)
        metrics = {
            f"hit_rate_at_{k}": hit_rate_at_k(first_ranks, k),
            f"mrr_at_{k}": mrr_at_k(first_ranks, k),
            "hit_rate": hit_rate_at_k(first_ranks, k),
            "mrr": mrr_at_k(first_ranks, k),
        }
        prompts, model_ids = [], {}
        if mode == "rag":
            answer_rows, judged = answer_and_judge(
                client, records, hits, evidence_spans(records, documents), config
            )
            model_ids = {
                key: judged.pop(key) for key in ("answer.model_id", "judge.model_id")
            }
            metrics |= judged
            rows = [r | a for r, a in zip(rows, answer_rows, strict=True)]
            prompts = ["answer_rag", "judge"]
        run_id = log_run(mode, k, config, chunks, metrics, rows, prompts, model_ids)
        print(
            f"{RUN_KINDS[mode]} k={k}: hit_rate {metrics['hit_rate']:.3f}, mrr {metrics['mrr']:.3f}"
            + (f", answer_score {metrics['answer_score']:.3f}" if mode == "rag" else "")
            + f" run {run_id}"
        )


def check_source_index(params: dict, config: dict) -> None:
    source, current = params.get("index_sha"), index_sha(config)
    if source != current:
        raise ValueError(
            f"source run used index_sha {source}, the current configuration has "
            f"{current}; re-judging needs the chunks the answers were given"
        )


def rebuild_hits(chunks: pd.DataFrame, chunk_ids) -> pd.DataFrame | None:
    chunk_ids = list(chunk_ids)
    if not chunk_ids:
        return None
    by_id = chunks.drop(columns="embedding", errors="ignore").set_index("chunk_id")
    missing = [c for c in chunk_ids if c not in by_id.index]
    if missing:
        raise ValueError(f"chunks not in the snapshot: {missing}")
    hits = by_id.loc[chunk_ids].reset_index()
    hits["rank"] = np.arange(1, len(hits) + 1)
    return hits


def load_source_run(run_id: str) -> tuple:
    run = mlflow.get_run(run_id)
    results = mlflow.load_table("results.json", run_ids=[run_id])
    results = results.drop(columns=["run_id"], errors="ignore")
    return run, results.to_dict("records")


def rejudge(run_id: str, snapshot: str | None) -> None:
    config = load_rag_config()
    start_experiment()
    run, source_rows = load_source_run(run_id)
    params, source_kind = run.data.params, run.data.tags.get("run_kind")
    if source_kind not in REJUDGE_KINDS:
        raise ValueError(f"run {run_id} is {source_kind}, not one of {REJUDGE_KINDS}")
    check_source_index(params, config)
    records = {r["id"]: r for r in load_eval_set()}
    unknown = [r["id"] for r in source_rows if r["id"] not in records]
    if unknown:
        raise ValueError(f"result ids not in the evaluation set: {unknown}")
    chunks = download_snapshot(snapshot)
    check_index_sha(chunks, config)
    documents = document_texts(chunks)
    client = make_client(config["llm"]["base_url"])
    llm = config["llm"]

    rows, judgements = [], []
    for source in source_rows:
        record = records[source["id"]]
        (span,) = evidence_spans([record], documents)
        hits = rebuild_hits(chunks, source["chunk_ids"])
        row, verdict = score_answer(
            client, record, source["answer"], source["chunk_ids"], hits, span, llm
        )
        kept = {
            k: source[k]
            for k in ("first_relevant_rank", "retrieved", "answer_latency_s")
            if k in source
        }
        rows.append({"id": row["id"], **kept, **row})
        judgements.append(verdict)

    source_metrics = run.data.metrics
    metrics = {
        **answer_metrics(rows),
        **call_metrics("judge", judgements),
        **{f"source.{k}": v for k, v in source_metrics.items()},
        **{
            k: v for k, v in source_metrics.items() if k.startswith(("hit_rate", "mrr"))
        },
        "cost_actual_usd": 0.0,
        "cost_list_price_usd": list_price_usd(
            judgements, llm["prices_usd_per_million_tokens"]
        ),
    }
    kind = REJUDGE_KINDS[source_kind]
    with mlflow.start_run(run_name=f"{run.info.run_name}_rejudge"):
        mlflow.set_tags(
            {
                "run_kind": kind,
                "source_run_id": run_id,
                "git_commit": git_commit(),
                "answer.model_id": run.data.tags.get("answer.model_id", ""),
                "judge.model_id": judgements[0].model_id,
            }
        )
        kept_params = {
            k: v
            for k, v in params.items()
            if k != "prompt_sha.judge" and not k.startswith("eval_set")
        }
        mlflow.log_params(
            {
                **kept_params,
                **eval_set_params(len(rows)),
                "source.eval_set_sha": params.get("eval_set_sha", ""),
                "llm.judge_model": llm["judge_model"],
            }
        )
        log_prompts(["judge"])
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(EVAL_SET), artifact_path="eval")
        mlflow.log_table(pd.DataFrame(rows), "results.json")
        new_id = mlflow.active_run().info.run_id
    print(
        f"{kind}: answer_score {metrics['answer_score']:.3f} "
        f"(source {source_metrics.get('answer_score', math.nan):.3f}) run {new_id}"
    )


def review_ids(hand_scores: Path = HAND_SCORES) -> list[str]:
    ids = [json.loads(line)["id"] for line in hand_scores.read_text().splitlines()]
    return ids + [i for i in JUDGE_ERROR_IDS if i not in ids]


def review_sheet(rows: list[dict], records: dict, chunks: pd.DataFrame) -> str:
    parts = [
        "# Hand check of the judge dimensions",
        "",
        (
            "Score each answer without looking at the judge: correctness, completeness "
            "and relevance 1-5; unsupported_claim and uses_context true or false "
            "(see prompts/judge.md). Write one line per answer to "
            "eval/hand_scores_dimensions.jsonl."
        ),
    ]
    for row in rows:
        record = records[row["id"]]
        hits = rebuild_hits(chunks, row["chunk_ids"])
        excerpts = "(none)" if hits is None else format_context(hits)
        parts += [
            "",
            f"## {row['id']}",
            "",
            f"**Question:** {record['question']}",
            "",
            f"**Reference answer:** {record['reference_answer']}",
            "",
            "**Answer:**",
            "",
            *[f"> {line}" for line in row["answer"].splitlines()],
            "",
            "<details><summary>Excerpts</summary>",
            "",
            excerpts,
            "",
            "</details>",
        ]
    return "\n".join(parts) + "\n"


def write_review_sheet(run_id: str, snapshot: str | None, out: Path) -> None:
    start_experiment()
    _, source_rows = load_source_run(run_id)
    by_id = {r["id"]: r for r in source_rows}
    rows = [by_id[i] for i in review_ids()]
    records = {r["id"]: r for r in load_eval_set()}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(review_sheet(rows, records, download_snapshot(snapshot)))
    print(f"{len(rows)} answers written to {out}")


def _present(value) -> bool:
    return value is not None and not (isinstance(value, float) and math.isnan(value))


def agreement_metrics(hand_rows: list[dict], judged: pd.DataFrame) -> dict:
    judged_by_id = judged.set_index("id").to_dict("index")
    if hand_rows and "score" in hand_rows[0]:
        pairs = [
            (int(h["score"]), int(judged_by_id[h["id"]]["judge_score"]))
            for h in hand_rows
            if _present(judged_by_id.get(h["id"], {}).get("judge_score"))
        ]
        diffs = np.array([abs(a - b) for a, b in pairs])
        return {
            "judge_agreement_n": len(pairs),
            "judge_agreement_exact": float(np.mean(diffs == 0)),
            "judge_agreement_within_1": float(np.mean(diffs <= 1)),
        }
    matched = [h for h in hand_rows if h["id"] in judged_by_id]
    metrics: dict = {"judge_agreement_n": len(matched)}
    for dim in (*SCORES, *FLAGS):
        pairs = [
            (h[dim], judged_by_id[h["id"]][dim])
            for h in matched
            if _present(h.get(dim)) and _present(judged_by_id[h["id"]].get(dim))
        ]
        metrics[f"judge_agreement.{dim}_n"] = len(pairs)
        if dim in SCORES:
            diffs = np.array([abs(int(a) - int(b)) for a, b in pairs])
            metrics[f"judge_agreement.{dim}_exact"] = _rate(diffs == 0)
            metrics[f"judge_agreement.{dim}_within_1"] = _rate(diffs <= 1)
        else:
            metrics[f"judge_agreement.{dim}_match"] = _rate(
                bool(a) == bool(b) for a, b in pairs
            )
    return metrics


def log_agreement(run_id: str, hand_scores: Path) -> None:
    hand = [json.loads(line) for line in hand_scores.read_text().splitlines() if line]
    start_experiment()
    results = mlflow.load_table("results.json", run_ids=[run_id])
    metrics = agreement_metrics(hand, results)
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(hand_scores), artifact_path="eval")
    print(json.dumps(metrics, indent=1))


def documents_from_chunks(chunks: pd.DataFrame) -> list[dict]:
    texts = document_texts(chunks)
    first = chunks.sort_values("start_char").groupby("doc_id").first()
    return [
        {
            "doc_id": doc_id,
            "text": text,
            **{
                c: first.loc[doc_id, c]
                for c in (
                    "ticker",
                    "section",
                    "accession",
                    "fiscal_year",
                    "filing_date",
                )
            },
        }
        for doc_id, text in texts.items()
    ]


def sweep_config(config: dict, chunk_words: int) -> dict:
    swept = copy.deepcopy(config)
    swept["index"]["chunk_words"] = chunk_words
    return swept


def chunk_sweep(sizes: list[int], snapshot: str | None) -> None:
    config = load_rag_config()
    records = load_eval_set()
    snapshot_chunks = download_snapshot(snapshot)
    check_index_sha(snapshot_chunks, config)
    documents = documents_from_chunks(snapshot_chunks)
    texts = {d["doc_id"]: d["text"] for d in documents}
    start_experiment()
    for size in sizes:
        swept = sweep_config(config, size)
        chunks = build_chunk_table(documents, swept)
        for column in ("chunks_table", "chunks_table_version"):
            chunks[column] = snapshot_chunks[column].iloc[0]
        chunks["embedding"] = list(
            embed(chunks["text"].tolist(), swept["index"]["embedding_model"])
        )
        hits = Retriever(chunks, swept).retrieve_many(
            [r["question"] for r in records],
            [r["ticker"] for r in records],
            max(CHUNK_SWEEP_K),
        )
        rows, first_ranks = retrieval_rows(records, hits, texts)
        metrics = {}
        for k in CHUNK_SWEEP_K:
            metrics[f"hit_rate_at_{k}"] = hit_rate_at_k(first_ranks, k)
            metrics[f"mrr_at_{k}"] = mrr_at_k(first_ranks, k)
        with mlflow.start_run(run_name=f"retrieval_only_chunk{size}"):
            mlflow.set_tags(
                {"run_kind": "retrieval_only_chunk_sweep", "git_commit": git_commit()}
            )
            mlflow.log_params(
                {
                    **run_params(swept, chunks),
                    "top_k": ",".join(map(str, CHUNK_SWEEP_K)),
                    "sweep.built_index_sha": index_sha(config),
                    **eval_set_params(len(rows)),
                }
            )
            mlflow.log_metrics(metrics)
            mlflow.log_table(pd.DataFrame(rows), "results.json")
            new_id = mlflow.active_run().info.run_id
        print(
            f"chunk_words {size}: {len(chunks)} chunks, index_sha {index_sha(swept)}, "
            + ", ".join(
                f"hit@{k} {metrics[f'hit_rate_at_{k}']:.3f}" for k in CHUNK_SWEEP_K
            )
            + f" run {new_id}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate filing Q&A")
    parser.add_argument(
        "mode",
        choices=[*RUN_KINDS, "agreement", "rejudge", "review-sheet", "chunk-sweep"],
    )
    parser.add_argument("--k", help="comma-separated top-k values")
    parser.add_argument("--snapshot", help="Volume path of chunks.parquet")
    parser.add_argument("--run-id", help="source run for agreement, rejudge, review")
    parser.add_argument("--hand-scores", default=str(HAND_SCORES))
    parser.add_argument("--chunk-words", default="200,300,500")
    args = parser.parse_args()
    if args.mode in ("agreement", "rejudge", "review-sheet") and not args.run_id:
        parser.error(f"{args.mode} needs --run-id")
    if args.mode == "agreement":
        log_agreement(args.run_id, Path(args.hand_scores))
    elif args.mode == "rejudge":
        rejudge(args.run_id, args.snapshot)
    elif args.mode == "review-sheet":
        write_review_sheet(args.run_id, args.snapshot, REVIEW_SHEET)
    elif args.mode == "chunk-sweep":
        chunk_sweep([int(w) for w in args.chunk_words.split(",")], args.snapshot)
    else:
        ks = (
            [int(k) for k in args.k.split(",")]
            if args.k
            else SWEEP_K.get(args.mode, [])
        )
        evaluate(args.mode, ks, args.snapshot)


if __name__ == "__main__":
    main()
