"""Latency of the two services through the port-forward: N sequential /predict
requests (one row each, cycling over the stored examples) and M /ask requests.
Each /ask is one Foundation Model API call."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import requests

EXAMPLES = Path(__file__).resolve().parent.parent / "deploy" / "examples"
QUESTIONS = [
    "What are the main risk factors?",
    "What does the 10-K say about product liability lawsuits?",
    "How did revenue change compared with the prior year?",
    "What does management say about liquidity and capital resources?",
]


def summarize(name: str, latencies: list[float], extra: str = "") -> None:
    ms = np.array(latencies) * 1000
    print(
        f"{name}: n={len(ms)} p50 {np.percentile(ms, 50):.1f} ms, "
        f"p95 {np.percentile(ms, 95):.1f} ms, max {ms.max():.1f} ms{extra}"
    )


def bench_predict(url: str, n: int) -> None:
    rows = json.loads((EXAMPLES / "predict.json").read_text())["rows"]
    session = requests.Session()
    session.post(
        f"{url}/predict", json={"rows": rows[:1]}, timeout=30
    ).raise_for_status()
    latencies = []
    for i in range(n):
        started = time.perf_counter()
        session.post(
            f"{url}/predict", json={"rows": [rows[i % len(rows)]]}, timeout=30
        ).raise_for_status()
        latencies.append(time.perf_counter() - started)
    summarize("/predict", latencies)


def bench_ask(url: str, n: int) -> None:
    tickers = ["JNJ", "KO", "JPM", "NVDA", "AAPL"]
    latencies, llm, tokens_in, tokens_out = [], [], 0, 0
    for i in range(n):
        payload = {"ticker": tickers[i % len(tickers)], "question": QUESTIONS[i % 4]}
        started = time.perf_counter()
        response = requests.post(f"{url}/ask", json=payload, timeout=120)
        response.raise_for_status()
        latencies.append(time.perf_counter() - started)
        body = response.json()
        llm.append(body["llm_latency_s"])
        tokens_in += body["prompt_tokens"]
        tokens_out += body["completion_tokens"]
    summarize(
        "/ask",
        latencies,
        f"; LLM call p50 {np.percentile(llm, 50) * 1000:.0f} ms; "
        f"tokens {tokens_in} in, {tokens_out} out",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ml", default="http://localhost:18000")
    parser.add_argument("--llm", default="http://localhost:18001")
    parser.add_argument("--predict", type=int, default=300)
    parser.add_argument("--ask", type=int, default=20)
    args = parser.parse_args()
    bench_predict(args.ml, args.predict)
    if args.ask:
        bench_ask(args.llm, args.ask)


if __name__ == "__main__":
    main()
