import re

WORD = re.compile(r"\S+")
SENTENCE_END = re.compile(r"[.!?;:][\"”’)\]]*$")


def _is_sentence_end(text: str, span: tuple[int, int]) -> bool:
    word = text[span[0] : span[1]]
    return bool(SENTENCE_END.search(word)) or text[span[1] : span[1] + 1] == "\n"


# A chunk ends at the last sentence end in the second half of its window, or at the
# window edge if there is none; the next chunk starts overlap_words before that end.
def split_words(
    text: str, chunk_words: int, overlap_words: int
) -> list[tuple[int, int]]:
    if not 0 <= overlap_words < chunk_words // 2:
        raise ValueError("overlap_words must be below half of chunk_words")
    spans = [m.span() for m in WORD.finditer(text)]
    if not spans:
        return []
    chunks = []
    start = 0
    while True:
        end = min(start + chunk_words, len(spans))
        if end < len(spans):
            earliest = start + chunk_words // 2
            for candidate in range(end, earliest, -1):
                if _is_sentence_end(text, spans[candidate - 1]):
                    end = candidate
                    break
        chunks.append((start, end))
        if end == len(spans):
            return [(spans[s][0], spans[e - 1][1]) for s, e in chunks]
        start = end - overlap_words


def chunk_document(document: dict, chunk_words: int, overlap_words: int) -> list[dict]:
    text = document["text"]
    return [
        {
            "chunk_id": f"{document['doc_id']}-{i:03d}",
            "doc_id": document["doc_id"],
            "ticker": document["ticker"],
            "section": document["section"],
            "chunk_index": i,
            "start_char": start,
            "end_char": end,
            "text": text[start:end],
            "n_words": len(text[start:end].split()),
        }
        for i, (start, end) in enumerate(split_words(text, chunk_words, overlap_words))
    ]
