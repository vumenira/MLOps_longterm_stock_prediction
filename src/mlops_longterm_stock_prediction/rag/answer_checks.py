import re

from mlops_longterm_stock_prediction.rag.prompts import REFUSAL

CHUNK_ID = re.compile(r"\[([A-Z]+-\d{4}-[0-9A-Z]+-\d{3})\]")
WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def cited_ids(text: str) -> list[str]:
    return sorted(set(CHUNK_ID.findall(text)))


def is_refusal(text: str) -> bool:
    return text.strip() == REFUSAL


def _words(text: str) -> list[str]:
    return WORD.findall(text.lower().replace("’", "'"))


def longest_shared_run(answer: str, evidence: str) -> int:
    a, b = _words(answer), _words(evidence)
    best = 0
    previous = [0] * (len(b) + 1)
    for word in a:
        current = [0] * (len(b) + 1)
        for j, other in enumerate(b, start=1):
            if word == other:
                current[j] = previous[j - 1] + 1
                best = max(best, current[j])
        previous = current
    return best


def check_answer(text: str, given_ids) -> dict:
    cited = cited_ids(text)
    given = set(given_ids)
    return {
        "cited": cited,
        "cited_unknown": [c for c in cited if c not in given],
        "refusal": is_refusal(text),
    }
