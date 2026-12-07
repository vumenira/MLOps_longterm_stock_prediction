import argparse
import json
from pathlib import Path

import mlflow

from mlops_longterm_stock_prediction.rag.answer_checks import check_answer
from mlops_longterm_stock_prediction.rag.config import load_rag_config
from mlops_longterm_stock_prediction.rag.embedding import embed
from mlops_longterm_stock_prediction.rag.index import download_snapshot
from mlops_longterm_stock_prediction.rag.llm import chat, make_client
from mlops_longterm_stock_prediction.rag.prompts import render
from mlops_longterm_stock_prediction.rag.qa import Retriever, format_context
from mlops_longterm_stock_prediction.rag.tracking import (
    git_commit,
    log_prompts,
    run_params,
    start_experiment,
)

FORECASTS = Path("eval/forecast_examples.json")
RISK_QUERY = (
    "the most significant risks that could cause the stock price and results to "
    "differ materially from expectations"
)


def format_quantiles(quantiles: dict) -> str:
    return "\n".join(
        f"- {float(q[1:]) * 100:.0f}th percentile: {value:+.1%}"
        for q, value in quantiles.items()
    )


def quantiles_repeated(explanation: str, quantiles: dict) -> bool:
    return all(
        f"{value:+.1%}".lstrip("+") in explanation for value in quantiles.values()
    )


def explain(client, retriever: Retriever, forecast: dict, config: dict, k: int) -> dict:
    vector = embed([RISK_QUERY], retriever.model)[0]
    hits = retriever.index.search(vector, forecast["ticker"], k, section="1A")
    prompt = render(
        "explain_forecast",
        ticker=forecast["ticker"],
        as_of=forecast["as_of"],
        model_version=f"{forecast['model']} v{forecast['model_version']}",
        quantiles=format_quantiles(forecast["quantiles"]),
        context=format_context(hits),
    )
    response = chat(client, prompt, config["llm"]["answer_model"], config["llm"])
    given = sorted(set(hits["chunk_id"]))
    checks = check_answer(response.text, given)
    return {
        "explanation": response.text,
        "chunk_ids": given,
        "cited": checks["cited"],
        "cited_unknown": checks["cited_unknown"],
        "quantiles_repeated": quantiles_repeated(response.text, forecast["quantiles"]),
        "response": response,
        "prompt": prompt,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Explain a forecast from 10-K risks")
    parser.add_argument("--ticker", required=True)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--snapshot", help="Volume path of chunks.parquet")
    args = parser.parse_args()

    forecasts = {f["ticker"]: f for f in json.loads(FORECASTS.read_text())}
    if args.ticker not in forecasts:
        raise SystemExit(
            f"no forecast for {args.ticker} in {FORECASTS}: {sorted(forecasts)}"
        )
    forecast = forecasts[args.ticker]

    config = load_rag_config()
    chunks = download_snapshot(args.snapshot)
    retriever = Retriever(chunks, config)
    client = make_client(config["llm"]["base_url"])
    result = explain(client, retriever, forecast, config, args.k)
    response = result["response"]

    start_experiment()
    with mlflow.start_run(run_name=f"explain_demo_{args.ticker}"):
        mlflow.set_tags(
            {
                "run_kind": "explain_demo",
                "git_commit": git_commit(),
                "llm.model_id": response.model_id,
                "forecast.model": forecast["model"],
                "forecast.model_version": forecast["model_version"],
            }
        )
        mlflow.log_params(
            {
                **run_params(config, chunks),
                "llm.answer_model": config["llm"]["answer_model"],
                "ticker": args.ticker,
                "forecast.as_of": forecast["as_of"],
                "top_k": args.k,
            }
        )
        log_prompts(["explain_forecast"])
        mlflow.log_metrics(
            {
                "tokens_in": response.prompt_tokens,
                "tokens_out": response.completion_tokens,
                "latency_s": response.latency_s,
                "n_cited": len(result["cited"]),
                "n_cited_unknown": len(result["cited_unknown"]),
                "quantiles_repeated": float(result["quantiles_repeated"]),
            }
        )
        mlflow.log_dict(forecast, "forecast.json")
        mlflow.log_text(result["prompt"], "prompt_rendered.md")
        mlflow.log_text(result["explanation"], "explanation.md")

    print(result["explanation"])
    print(f"\nchunks given: {result['chunk_ids']}")
    print(f"cited: {result['cited']}, unknown: {result['cited_unknown']}")
    print(f"quantiles repeated: {result['quantiles_repeated']}")


if __name__ == "__main__":
    main()
