from pathlib import Path

import pytest

from mlops_longterm_stock_prediction.rag.config import load_rag_config
from mlops_longterm_stock_prediction.rag.corpus import (
    CorpusQualityError,
    Filing,
    build_documents,
    check_corpus,
    extract_section,
    html_to_text,
)

FIXTURE = Path(__file__).parent / "fixtures" / "aapl_10k_2026.txt"
INDEX = load_rag_config()["index"]
RISK = INDEX["section_patterns"]["1A"]

AAPL = Filing(
    ticker="AAPL",
    cik="0000320193",
    accession="0000320193-26-000026",
    filing_date="2026-11-03",
    report_date="2026-09-26",
    primary_document="aapl-20260926.htm",
)


def body(words: int) -> str:
    return "\n".join(["Sentence about a risk."] * (words // 4))


def test_inline_reference_stays_in_its_sentence():
    html = (
        "<p>As described in <a href='#x'>Item 1A. Risk Factors</a>, sales may fall.</p>"
    )
    assert html_to_text(html) == (
        "As described in Item 1A. Risk Factors, sales may fall."
    )


def test_table_of_contents_heading_is_skipped():
    text = "\n".join(
        [
            "Item 1A. Risk Factors 5",
            "Item 1B. Unresolved Staff Comments 12",
            "Item 1A. Risk Factors",
            body(400),
            "Item 1B. Unresolved Staff Comments",
        ]
    )
    section = extract_section(text, RISK["start"], RISK["end"])
    assert section.splitlines()[0] == "Item 1A. Risk Factors"
    assert len(section.split()) >= 400


def test_heading_without_end_is_not_a_section():
    assert extract_section("Item 1A. Risk Factors\n" + body(400), **RISK) is None


def test_fixture_gives_both_sections():
    documents = build_documents(AAPL, FIXTURE.read_text(), INDEX)
    by_section = {d["section"]: d for d in documents}
    assert set(by_section) == {"1A", "7"}
    assert by_section["1A"]["text"].startswith("Item 1A. Risk Factors")
    assert by_section["7"]["text"].startswith("Item 7. Management")
    assert by_section["1A"]["doc_id"] == "AAPL-2026-1A"
    for document in documents:
        assert document["n_words"] >= INDEX["min_section_words"]
        assert document["accession"] == AAPL.accession
        assert "Item 1B." not in document["text"]
    check_corpus(documents, {**INDEX, "tickers": ["AAPL"]})


def doc(ticker: str, section: str, n_words: int) -> dict:
    return {"ticker": ticker, "section": section, "n_words": n_words}


def test_gate_names_ticker_and_item_of_a_missing_section():
    config = {**INDEX, "tickers": ["KO", "JNJ"]}
    documents = [doc("KO", "1A", 5000), doc("KO", "7", 5000), doc("JNJ", "1A", 5000)]
    with pytest.raises(CorpusQualityError, match="JNJ Item 7: section not found"):
        check_corpus(documents, config)


def test_gate_fails_on_a_short_section():
    config = {**INDEX, "tickers": ["KO"]}
    documents = [doc("KO", "1A", 5000), doc("KO", "7", 10)]
    with pytest.raises(CorpusQualityError, match="KO Item 7: 10 words"):
        check_corpus(documents, config)
