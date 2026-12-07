from pathlib import Path
from string import Template

import pandas as pd
import pytest

from mlops_longterm_stock_prediction.rag.chunking import chunk_document
from mlops_longterm_stock_prediction.rag.evalset import load_eval_set
from mlops_longterm_stock_prediction.rag.prompts import prompt_path, render
from mlops_longterm_stock_prediction.rag.qa import format_context

ROOT = Path(__file__).parents[1]
RECORDS = load_eval_set(ROOT / "eval" / "filing_qa.jsonl")
FIXTURE = Path(__file__).parent / "fixtures" / "aapl_10k_2026.txt"
ANSWER_PROMPTS = ("answer_rag", "answer_no_retrieval")


def apple_chunks() -> pd.DataFrame:
    document = {
        "doc_id": "AAPL-2026-1A",
        "ticker": "AAPL",
        "section": "1A",
        "text": FIXTURE.read_text()[:40_000],
    }
    return pd.DataFrame(chunk_document(document, 300, 50)).head(5)


# Chunks of another company stand in for retrieval, so any occurrence of the
# question's own reference or evidence would be a leak, not a retrieved excerpt.
def other_company_context(record: dict) -> str:
    if record["ticker"] != "AAPL":
        return format_context(apple_chunks())
    others = [r for r in RECORDS if r["ticker"] == "MSFT"]
    return format_context(
        pd.DataFrame(
            {
                "chunk_id": [r["id"] for r in others],
                "text": [r["evidence"] for r in others],
            }
        )
    )


@pytest.mark.parametrize("record", RECORDS, ids=lambda r: r["id"])
def test_answer_prompts_never_contain_reference_or_evidence(record):
    prompts = [
        render(
            "answer_rag",
            ticker=record["ticker"],
            question=record["question"],
            context=other_company_context(record),
        ),
        render(
            "answer_no_retrieval", ticker=record["ticker"], question=record["question"]
        ),
    ]
    for prompt in prompts:
        assert record["reference_answer"] not in prompt
        assert record["evidence"] not in prompt


@pytest.mark.parametrize("name", ANSWER_PROMPTS)
def test_answer_templates_use_only_ticker_question_context(name):
    identifiers = set(Template(prompt_path(name).read_text()).get_identifiers())
    assert identifiers <= {"ticker", "question", "context"}
    assert {"ticker", "question"} <= identifiers


def test_only_the_judge_sees_the_reference_answer():
    identifiers = set(Template(prompt_path("judge").read_text()).get_identifiers())
    assert "reference_answer" in identifiers
