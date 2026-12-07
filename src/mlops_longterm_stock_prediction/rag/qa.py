import argparse

import pandas as pd

from mlops_longterm_stock_prediction.rag.answer_checks import check_answer
from mlops_longterm_stock_prediction.rag.config import load_rag_config
from mlops_longterm_stock_prediction.rag.embedding import embed
from mlops_longterm_stock_prediction.rag.index import ChunkIndex, download_snapshot
from mlops_longterm_stock_prediction.rag.llm import chat, make_client
from mlops_longterm_stock_prediction.rag.prompts import render


def format_context(hits: pd.DataFrame) -> str:
    return "\n\n".join(
        f"[{row.chunk_id}] {row.text}" for row in hits.itertuples(index=False)
    )


class Retriever:
    def __init__(self, chunks: pd.DataFrame, config: dict):
        self.index = ChunkIndex(chunks, config)
        self.model = config["index"]["embedding_model"]
        self.top_k = config["retrieval"]["top_k"]

    def retrieve_many(
        self, questions: list[str], tickers: list[str], k: int | None = None
    ) -> list[pd.DataFrame]:
        vectors = embed(questions, self.model)
        return [
            self.index.search(vector, ticker, k or self.top_k)
            for vector, ticker in zip(vectors, tickers, strict=True)
        ]

    def retrieve(self, question: str, ticker: str, k: int | None = None):
        return self.retrieve_many([question], [ticker], k)[0]


def answer_from_hits(
    client, question: str, ticker: str, hits: pd.DataFrame, config: dict
) -> dict:
    prompt = render(
        "answer_rag", ticker=ticker, question=question, context=format_context(hits)
    )
    response = chat(client, prompt, config["llm"]["answer_model"], config["llm"])
    chunk_ids = hits["chunk_id"].tolist()
    return {
        "answer": response.text,
        "chunk_ids": chunk_ids,
        **check_answer(response.text, chunk_ids),
        "response": response,
    }


def answer_with_retrieval(
    client, retriever: Retriever, question: str, ticker: str, config: dict, k=None
) -> dict:
    hits = retriever.retrieve(question, ticker, k)
    return answer_from_hits(client, question, ticker, hits, config)


def answer_without_retrieval(client, question: str, ticker: str, config: dict) -> dict:
    prompt = render("answer_no_retrieval", ticker=ticker, question=question)
    response = chat(client, prompt, config["llm"]["answer_model"], config["llm"])
    return {
        "answer": response.text,
        "chunk_ids": [],
        **check_answer(response.text, []),
        "response": response,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a question about a 10-K")
    parser.add_argument("--ticker", required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--k", type=int)
    parser.add_argument("--snapshot", help="Volume path of chunks.parquet")
    parser.add_argument("--no-retrieval", action="store_true")
    args = parser.parse_args()

    config = load_rag_config()
    client = make_client(config["llm"]["base_url"])
    if args.no_retrieval:
        result = answer_without_retrieval(client, args.question, args.ticker, config)
    else:
        retriever = Retriever(download_snapshot(args.snapshot), config)
        result = answer_with_retrieval(
            client, retriever, args.question, args.ticker, config, args.k
        )
    response = result["response"]
    print(result["answer"])
    print(f"\nchunks given: {result['chunk_ids']}")
    print(
        f"cited: {result['cited']}, unknown: {result['cited_unknown']}, "
        f"refusal: {result['refusal']}"
    )
    print(
        f"{response.model_id}: {response.prompt_tokens} in, "
        f"{response.completion_tokens} out, {response.latency_s:.2f}s"
    )


if __name__ == "__main__":
    main()
