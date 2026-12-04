import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from mlops_longterm_stock_prediction.rag.config import load_rag_config
from mlops_longterm_stock_prediction.rag.index import download_snapshot
from mlops_longterm_stock_prediction.rag.llm import chat, make_client
from mlops_longterm_stock_prediction.rag.prompts import prompt_sha, render

CANDIDATES_DIR = Path("eval/candidates")
MIN_PASSAGE_WORDS = 200


def sample_passages(chunks: pd.DataFrame, per_section: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    usable = chunks[chunks["n_words"] >= MIN_PASSAGE_WORDS]
    picks = []
    for _, group in usable.groupby(["ticker", "section"], sort=True):
        # Skip the first chunk of a section: it is mostly the heading and boilerplate.
        group = group[group["chunk_index"] > 0]
        picks.append(group.iloc[rng.choice(len(group), per_section, replace=False)])
    return pd.concat(picks, ignore_index=True)


def parse_candidates(text: str) -> list[dict]:
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if not match:
        return []
    try:
        items = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    keys = {"question", "evidence", "reference_answer"}
    return [item for item in items if isinstance(item, dict) and keys <= set(item)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate candidate eval questions")
    parser.add_argument("--per-section", type=int, default=2)
    parser.add_argument("--questions-per-passage", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--snapshot", help="Volume path of chunks.parquet")
    args = parser.parse_args()

    config = load_rag_config()
    llm = config["llm"]
    client = make_client(llm["base_url"])
    passages = sample_passages(
        download_snapshot(args.snapshot), args.per_section, args.seed
    )
    sha = prompt_sha("generate_questions")
    CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
    raw_path = CANDIDATES_DIR / f"raw_{sha[:12]}.jsonl"

    n_candidates = 0
    with raw_path.open("w") as raw:
        for passage in passages.itertuples(index=False):
            prompt = render(
                "generate_questions",
                section=f"Item {passage.section}",
                passage=passage.text,
                n=args.questions_per_passage,
            )
            response = chat(client, prompt, llm["generation_model"], llm)
            candidates = parse_candidates(response.text)
            n_candidates += len(candidates)
            record = {
                "ticker": passage.ticker,
                "doc_id": passage.doc_id,
                "chunk_id": passage.chunk_id,
                "prompt_sha": sha,
                "model": response.model,
                "model_id": response.model_id,
                "seed": args.seed,
                "raw_response": response.text,
                "candidates": candidates,
            }
            raw.write(json.dumps(record) + "\n")
            print(f"{passage.chunk_id}: {len(candidates)} candidates")
    print(f"{len(passages)} passages, {n_candidates} candidates -> {raw_path}")


if __name__ == "__main__":
    main()
