import argparse
import json
import re
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from mlops_longterm_stock_prediction.rag.config import load_rag_config
from mlops_longterm_stock_prediction.rag.evalset import (
    EVAL_SET,
    EVAL_SET_HASH_VERSION,
    document_texts,
    eval_set_sha,
    load_eval_set,
    locate_evidence,
)
from mlops_longterm_stock_prediction.rag.index import download_snapshot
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
SWEEP_K = {"retrieval": [1, 3, 5, 10], "rag": [3, 5, 10]}
MAX_SCORE = 5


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


def parse_judge(text: str) -> tuple[int | None, bool]:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            verdict = json.loads(match.group(0))
            score = int(verdict["score"])
            if 1 <= score <= MAX_SCORE:
                return score, bool(verdict.get("hallucinated_source", False))
        except (ValueError, KeyError, TypeError):
            pass
    return None, False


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


def answer_and_judge(
    client, records, hits_per_record, config
) -> tuple[list[dict], dict]:
    llm = config["llm"]
    rows, answers, judgements = [], [], []
    for record, hits in zip(records, hits_per_record, strict=True):
        if hits is None:
            result = answer_without_retrieval(
                client, record["question"], record["ticker"], config
            )
            context = ""
        else:
            result = answer_from_hits(
                client, record["question"], record["ticker"], hits, config
            )
            context = format_context(hits)
        verdict = judge(client, record, result["answer"], context, llm)
        score, hallucinated = parse_judge(verdict.text)
        answers.append(result["response"])
        judgements.append(verdict)
        rows.append(
            {
                "id": record["id"],
                "answer": result["answer"],
                "chunk_ids": result["chunk_ids"],
                "judge_score": score,
                "hallucinated_source": hallucinated,
                "judge_raw": verdict.text,
                "answer_latency_s": result["response"].latency_s,
            }
        )
        print(f"{record['id']}: judge {score}")
    scores = [r["judge_score"] for r in rows if r["judge_score"] is not None]
    metrics = {
        "judge_score_mean": float(np.mean(scores)),
        "answer_score": float((np.mean(scores) - 1) / (MAX_SCORE - 1)),
        "judge_unparsed": len(rows) - len(scores),
        "hallucinated_source_rate": float(
            np.mean([r["hallucinated_source"] for r in rows])
        ),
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


def retrieval_rows(records, hits_per_record, documents) -> tuple[list[dict], list]:
    rows, first_ranks = [], []
    for record, hits in zip(records, hits_per_record, strict=True):
        span = locate_evidence(record["evidence"], documents[record["doc_id"]])
        if span is None:
            raise ValueError(
                f"{record['id']}: evidence not found in {record['doc_id']}"
            )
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


def log_run(mode, k, config, chunks, metrics, rows, prompts, model_ids):
    llm = config["llm"]
    with mlflow.start_run(run_name=f"{RUN_KINDS[mode]}" + (f"_k{k}" if k else "")):
        mlflow.set_tags(
            {"run_kind": RUN_KINDS[mode], "git_commit": git_commit(), **model_ids}
        )
        params = {
            **run_params(config, chunks),
            "top_k": k if k else "none",
            "eval_set_sha": eval_set_sha()[:12],
            "eval_set_hash_version": EVAL_SET_HASH_VERSION,
            "eval_set_records": len(rows),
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
        rows, metrics = answer_and_judge(client, records, [None] * len(records), config)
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
            answer_rows, answer_metrics = answer_and_judge(
                client, records, hits, config
            )
            model_ids = {
                key: answer_metrics.pop(key)
                for key in ("answer.model_id", "judge.model_id")
            }
            metrics |= answer_metrics
            rows = [r | a for r, a in zip(rows, answer_rows, strict=True)]
            prompts = ["answer_rag", "judge"]
        run_id = log_run(mode, k, config, chunks, metrics, rows, prompts, model_ids)
        print(
            f"{RUN_KINDS[mode]} k={k}: hit_rate {metrics['hit_rate']:.3f}, mrr {metrics['mrr']:.3f}"
            + (f", answer_score {metrics['answer_score']:.3f}" if mode == "rag" else "")
            + f" run {run_id}"
        )


def log_agreement(run_id: str, hand_scores: Path) -> None:
    hand = {
        r["id"]: int(r["score"])
        for r in map(json.loads, hand_scores.read_text().splitlines())
        if r
    }
    start_experiment()
    results = mlflow.load_table("results.json", run_ids=[run_id])
    judged = dict(zip(results["id"], results["judge_score"], strict=True))
    pairs = [(hand[i], judged[i]) for i in hand if judged.get(i) is not None]
    diffs = np.array([abs(h - j) for h, j in pairs])
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics(
            {
                "judge_agreement_n": len(pairs),
                "judge_agreement_exact": float(np.mean(diffs == 0)),
                "judge_agreement_within_1": float(np.mean(diffs <= 1)),
            }
        )
        mlflow.log_artifact(str(hand_scores), artifact_path="eval")
    print(
        f"{len(pairs)} pairs: exact {np.mean(diffs == 0):.2f}, within 1 {np.mean(diffs <= 1):.2f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate filing Q&A")
    parser.add_argument("mode", choices=[*RUN_KINDS, "agreement"])
    parser.add_argument("--k", help="comma-separated top-k values")
    parser.add_argument("--snapshot", help="Volume path of chunks.parquet")
    parser.add_argument("--run-id", help="rag run to add judge agreement to")
    parser.add_argument("--hand-scores", default="eval/hand_scores.jsonl")
    args = parser.parse_args()
    if args.mode == "agreement":
        log_agreement(args.run_id, Path(args.hand_scores))
        return
    ks = [int(k) for k in args.k.split(",")] if args.k else SWEEP_K.get(args.mode, [])
    evaluate(args.mode, ks, args.snapshot)


if __name__ == "__main__":
    main()
