import os
import time
from collections.abc import Callable
from pathlib import Path

import pandas as pd
from fastapi.responses import JSONResponse
from prometheus_client import Counter
from pydantic import BaseModel, Field

from mlops_longterm_stock_prediction.rag.config import (
    config_sha,
    index_sha,
    load_rag_config,
)
from mlops_longterm_stock_prediction.rag.index import (
    StaleIndexError,
    check_index_sha,
    download_snapshot,
)
from mlops_longterm_stock_prediction.rag.llm import make_client
from mlops_longterm_stock_prediction.rag.prompts import prompt_sha
from mlops_longterm_stock_prediction.rag.qa import Retriever, answer_from_hits
from mlops_longterm_stock_prediction.serving.common import (
    RETRY_SECONDS,
    LoadError,
    create_service,
    not_ready_response,
)

DEFAULT_SNAPSHOT_DIR = "/data"
SELF_TEST_QUERY = "What are the main risk factors?"
PROMPTS = ("answer_rag",)


class AskRequest(BaseModel):
    ticker: str = Field(min_length=1)
    question: str = Field(min_length=1, max_length=2000)
    k: int | None = Field(default=None, ge=1, le=20)


class RetrieveRequest(BaseModel):
    ticker: str = Field(min_length=1)
    query: str = Field(min_length=1, max_length=2000)
    k: int | None = Field(default=None, ge=1, le=20)


def unknown_ticker_response(ticker: str, tickers: set[str]) -> JSONResponse:
    return JSONResponse(
        {
            "detail": f"unknown ticker {ticker}; the index has {', '.join(sorted(tickers))}"
        },
        status_code=422,
    )


def snapshot_from_volume() -> pd.DataFrame:
    local = (
        Path(os.environ.get("SNAPSHOT_DIR", DEFAULT_SNAPSHOT_DIR)) / "chunks.parquet"
    )
    return download_snapshot(os.environ.get("SNAPSHOT_PATH") or None, local)


def load_index(
    config: dict,
    load_snapshot: Callable[[], pd.DataFrame],
    client_factory: Callable,
) -> tuple[dict, dict]:
    chunks = load_snapshot()
    try:
        check_index_sha(chunks, config)
    except StaleIndexError as error:
        raise LoadError(
            str(error),
            index_sha_expected=index_sha(config),
            index_sha_found=sorted(set(chunks["index_sha"])),
        ) from error
    retriever = Retriever(chunks, config)
    tickers = sorted(chunks["ticker"].unique())
    if retriever.retrieve(SELF_TEST_QUERY, tickers[0]).empty:
        raise LoadError(f"self-test query found no chunks for {tickers[0]}")
    info = {
        "config_sha": config_sha(config),
        "index_sha": index_sha(config),
        "prompt_sha": {name: prompt_sha(name)[:12] for name in PROMPTS},
        "embedding_model": config["index"]["embedding_model"],
        "answer_model": config["llm"]["answer_model"],
        "top_k": config["retrieval"]["top_k"],
        "n_chunks": len(chunks),
        "tickers": tickers,
    }
    resources = {
        "retriever": retriever,
        "client": client_factory(config["llm"]["base_url"]),
        "tickers": set(tickers),
    }
    return info, resources


def create_app(
    config: dict | None = None,
    load_snapshot: Callable[[], pd.DataFrame] = snapshot_from_volume,
    client_factory: Callable = make_client,
    retry_seconds: float = RETRY_SECONDS,
):
    config = config or load_rag_config(os.environ.get("RAG_CONFIG") or None)
    app = create_service(
        "llm-service",
        lambda: load_index(config, load_snapshot, client_factory),
        retry_seconds,
    )
    state, registry = app.state.readiness, app.state.metrics.registry
    tokens = Counter(
        "llm_tokens_total", "LLM tokens by direction", ["direction"], registry=registry
    )
    refusals = Counter(
        "answers_refused_total",
        "Answers that are the refusal sentence",
        registry=registry,
    )
    unknown_citations = Counter(
        "answers_unknown_citation_total",
        "Answers citing a chunk id that was not given to the model",
        registry=registry,
    )
    errors = Counter(
        "ask_errors_total",
        "Rejected or failed /ask requests",
        ["reason"],
        registry=registry,
    )

    @app.post("/ask")
    def ask(request: AskRequest):
        if not state.ready:
            errors.labels(reason="not_ready").inc()
            return not_ready_response(state)
        resources = state.resources
        if request.ticker not in resources["tickers"]:
            errors.labels(reason="unknown_ticker").inc()
            return unknown_ticker_response(request.ticker, resources["tickers"])
        started = time.perf_counter()
        hits = resources["retriever"].retrieve(
            request.question, request.ticker, request.k
        )
        try:
            result = answer_from_hits(
                resources["client"], request.question, request.ticker, hits, config
            )
        except Exception as error:  # noqa: BLE001 - counted and returned as 502
            errors.labels(reason="llm").inc()
            return JSONResponse(
                {"detail": f"LLM call failed: {error}"}, status_code=502
            )
        response = result["response"]
        tokens.labels(direction="in").inc(response.prompt_tokens)
        tokens.labels(direction="out").inc(response.completion_tokens)
        if result["refusal"]:
            refusals.inc()
        if result["cited_unknown"]:
            unknown_citations.inc()
        return {
            "ticker": request.ticker,
            "question": request.question,
            "answer": result["answer"],
            "chunk_ids": result["chunk_ids"],
            "cited": result["cited"],
            "cited_unknown": result["cited_unknown"],
            "refusal": result["refusal"],
            "model": response.model,
            "model_id": response.model_id,
            "prompt_tokens": response.prompt_tokens,
            "completion_tokens": response.completion_tokens,
            "llm_latency_s": round(response.latency_s, 3),
            "latency_s": round(time.perf_counter() - started, 3),
        }

    @app.post("/retrieve")
    def retrieve(request: RetrieveRequest):
        if not state.ready:
            return not_ready_response(state)
        resources = state.resources
        if request.ticker not in resources["tickers"]:
            return unknown_ticker_response(request.ticker, resources["tickers"])
        started = time.perf_counter()
        hits = resources["retriever"].retrieve(request.query, request.ticker, request.k)
        return {
            "ticker": request.ticker,
            "query": request.query,
            "index_sha": state.info["index_sha"],
            "chunks": [
                {
                    "chunk_id": row.chunk_id,
                    "section": row.section,
                    "score": round(float(row.score), 4),
                    "text": row.text,
                }
                for row in hits.itertuples(index=False)
            ],
            "latency_s": round(time.perf_counter() - started, 3),
        }

    return app
