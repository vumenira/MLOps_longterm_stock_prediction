import json
from pathlib import Path

import pandas as pd

from mlops_longterm_stock_prediction.rag.evalset import (
    MIN_RECORDS,
    document_texts,
    eval_set_sha,
    load_eval_set,
    locate_evidence,
    names_in,
    rule_problems,
    shared_phrase,
)

EVAL_SET = Path(__file__).parents[1] / "eval" / "filing_qa.jsonl"


def test_committed_eval_set_follows_the_rules():
    records = load_eval_set(EVAL_SET)
    assert len(records) >= MIN_RECORDS
    assert rule_problems(records) == []


def test_every_company_has_three_questions():
    counts = pd.Series([r["ticker"] for r in load_eval_set(EVAL_SET)]).value_counts()
    assert len(counts) == 12
    assert (counts == 3).all()


def test_five_shared_words_are_reported_with_the_question_id():
    record = {
        "id": "KO-9",
        "ticker": "KO",
        "question": "Why could maintaining local data centers in individual countries hurt?",
        "doc_id": "KO-2025-1A",
        "evidence": "Maintaining local data centers in individual countries could add costs.",
        "reference_answer": "Costs.",
        "generated_by": "model",
        "reviewed": "yes",
    }
    problems = rule_problems([record])
    assert any(p.startswith("KO-9: question shares") for p in problems)


def test_four_shared_words_are_allowed():
    assert shared_phrase("why one two three four now", "x one two three four y") is None
    assert shared_phrase("one two three four five", "x one two three four five") == (
        "one two three four five"
    )


def test_company_name_and_ticker_are_found():
    assert names_in("What did Coca-Cola say?", "KO") == ["Coca-Cola"]
    assert names_in("Is KO exposed?", "KO") == ["KO"]
    assert names_in("What is the kind of risk?", "KO") == []


def test_missing_field_is_reported():
    problems = rule_problems([{"id": "X-1", "ticker": "KO", "question": "q"}])
    assert any("X-1: missing" in p for p in problems)


def test_evidence_is_found_across_line_breaks_in_rebuilt_document():
    text = "Item 1A. Risk Factors\nDemand may fall.\nCosts may rise sharply."
    chunks = pd.DataFrame(
        {
            "doc_id": ["D", "D"],
            "start_char": [0, 22],
            "text": [text[:38], text[22:]],
        }
    )
    document = document_texts(chunks)["D"]
    assert document == text
    span = locate_evidence("Demand may fall. Costs may rise", document)
    assert span is not None
    assert document[span[0] : span[1]] == "Demand may fall.\nCosts may rise"


def test_hash_ignores_review_metadata_but_not_the_question(tmp_path):
    records = load_eval_set(EVAL_SET)[:3]
    path = tmp_path / "set.jsonl"

    def write(rows):
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return eval_set_sha(path)

    before = write(records)
    assert write([{**records[0], "reviewed": "someone else"}, *records[1:]]) == before
    assert write([*reversed(records)]) == before
    assert write([{**records[0], "question": "Other?"}, *records[1:]]) != before
