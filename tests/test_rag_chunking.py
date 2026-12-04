import itertools

import pytest

from mlops_longterm_stock_prediction.rag.chunking import chunk_document, split_words


def numbered_text(n_words: int, sentence_every: int = 7) -> str:
    words = [
        f"w{i}." if (i + 1) % sentence_every == 0 else f"w{i}" for i in range(n_words)
    ]
    return " ".join(words)


def document(text: str) -> dict:
    return {"doc_id": "KO-2025-1A", "ticker": "KO", "section": "1A", "text": text}


def test_consecutive_chunks_share_the_overlap():
    chunks = chunk_document(document(numbered_text(1000)), 300, 50)
    assert len(chunks) > 3
    for first, second in itertools.pairwise(chunks):
        assert first["text"].split()[-50:] == second["text"].split()[:50]


def test_no_chunk_exceeds_the_size():
    chunks = chunk_document(document(numbered_text(1000)), 300, 50)
    assert max(c["n_words"] for c in chunks) <= 300


def test_chunks_end_at_a_sentence_when_possible():
    chunks = chunk_document(document(numbered_text(1000)), 300, 50)
    assert all(c["text"].endswith(".") for c in chunks[:-1])


def test_without_sentence_ends_the_window_edge_is_used():
    chunks = chunk_document(
        document(numbered_text(1000, sentence_every=10**6)), 300, 50
    )
    assert [c["n_words"] for c in chunks[:-1]] == [300] * (len(chunks) - 1)


def test_offsets_slice_back_to_the_chunk_text():
    text = "Line one ends here.\nSecond   line with  spaces.\n" + numbered_text(700)
    doc = document(text)
    for chunk in chunk_document(doc, 300, 50):
        assert text[chunk["start_char"] : chunk["end_char"]] == chunk["text"]
        assert chunk["chunk_id"].startswith("KO-2025-1A-")


def test_short_document_is_one_chunk():
    chunks = chunk_document(document("Only a few words here."), 300, 50)
    assert len(chunks) == 1
    assert chunks[0]["text"] == "Only a few words here."


def test_last_chunk_reaches_the_end():
    text = numbered_text(1000)
    assert split_words(text, 300, 50)[-1][1] == len(text)


def test_overlap_must_be_below_half_the_size():
    with pytest.raises(ValueError):
        split_words("a b c", 100, 50)
