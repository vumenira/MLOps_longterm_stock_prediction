import argparse
import hashlib
import json
import re
from pathlib import Path

import pandas as pd

EVAL_SET = Path("eval/filing_qa.jsonl")
FIELDS = (
    "id",
    "ticker",
    "question",
    "doc_id",
    "evidence",
    "reference_answer",
    "generated_by",
    "reviewed",
)
CONTENT_FIELDS = ("id", "ticker", "question", "doc_id", "evidence", "reference_answer")
EVAL_SET_HASH_VERSION = "content-v1"
MIN_RECORDS = 30
SHARED_WORDS = 5

COMPANY_NAMES = {
    "AAPL": ["Apple"],
    "MSFT": ["Microsoft"],
    "NVDA": ["NVIDIA"],
    "GOOGL": ["Alphabet", "Google"],
    "AMZN": ["Amazon"],
    "WMT": ["Walmart"],
    "PG": ["Procter", "Gamble", "P&G"],
    "KO": ["Coca-Cola", "Coca Cola"],
    "JPM": ["JPMorgan", "JPMorganChase", "Chase"],
    "JNJ": ["Johnson & Johnson", "J&J"],
    "UNH": ["UnitedHealth", "Optum"],
    "CVX": ["Chevron"],
}


def load_eval_set(path: Path = EVAL_SET) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def eval_set_sha(path: Path = EVAL_SET) -> str:
    content = sorted(
        ({f: r.get(f) for f in CONTENT_FIELDS} for r in load_eval_set(path)),
        key=lambda r: r["id"],
    )
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower().replace("’", "'"))


def shared_phrase(question: str, evidence: str, n: int = SHARED_WORDS) -> str | None:
    evidence_words = words(evidence)
    phrases = {
        tuple(evidence_words[i : i + n]) for i in range(len(evidence_words) - n + 1)
    }
    question_words = words(question)
    for i in range(len(question_words) - n + 1):
        if tuple(question_words[i : i + n]) in phrases:
            return " ".join(question_words[i : i + n])
    return None


def names_in(question: str, ticker: str) -> list[str]:
    found = [
        name
        for name in COMPANY_NAMES.get(ticker, [])
        if re.search(rf"\b{re.escape(name)}\b", question, re.IGNORECASE)
    ]
    if re.search(rf"\b{re.escape(ticker)}\b", question):
        found.append(ticker)
    return found


def rule_problems(records: list[dict]) -> list[str]:
    problems = []
    if len(records) < MIN_RECORDS:
        problems.append(f"{len(records)} records < {MIN_RECORDS}")
    ids = [r.get("id") for r in records]
    if len(set(ids)) != len(ids):
        problems.append("duplicate ids")
    for record in records:
        rid = record.get("id", "?")
        missing = [f for f in FIELDS if record.get(f) in (None, "")]
        if missing:
            problems.append(f"{rid}: missing {missing}")
            continue
        if names := names_in(record["question"], record["ticker"]):
            problems.append(f"{rid}: question names the company {names}")
        if phrase := shared_phrase(record["question"], record["evidence"]):
            problems.append(f"{rid}: question shares '{phrase}' with the evidence")
    return problems


def document_texts(chunks: pd.DataFrame) -> dict[str, str]:
    texts = {}
    for doc_id, group in chunks.groupby("doc_id"):
        buffer: list[str] = []
        for chunk in group.sort_values("start_char").itertuples(index=False):
            end = chunk.start_char + len(chunk.text)
            if len(buffer) < end:
                buffer.extend(" " * (end - len(buffer)))
            buffer[chunk.start_char : end] = chunk.text
        texts[doc_id] = "".join(buffer)
    return texts


# Whitespace in the document (line breaks between HTML blocks) may differ from the
# evidence as copied, so the evidence words are matched with any whitespace between.
def locate_evidence(evidence: str, document: str) -> tuple[int, int] | None:
    tokens = evidence.split()
    if not tokens:
        return None
    pattern = r"\s+".join(re.escape(t) for t in tokens)
    match = re.search(pattern, document)
    return match.span() if match else None


def evidence_problems(records: list[dict], documents: dict[str, str]) -> list[str]:
    problems = []
    for record in records:
        document = documents.get(record["doc_id"])
        if document is None:
            problems.append(
                f"{record['id']}: document {record['doc_id']} not in corpus"
            )
        elif locate_evidence(record["evidence"], document) is None:
            problems.append(f"{record['id']}: evidence not found in {record['doc_id']}")
    return problems


def main() -> None:
    from mlops_longterm_stock_prediction.rag.index import download_snapshot

    parser = argparse.ArgumentParser(description="Check the evaluation set")
    parser.add_argument("--snapshot", help="Volume path of chunks.parquet")
    args = parser.parse_args()

    records = load_eval_set()
    documents = document_texts(download_snapshot(args.snapshot))
    problems = rule_problems(records) + evidence_problems(records, documents)
    for problem in problems:
        print(problem)
    print(f"{len(records)} records, {len(problems)} problems")
    raise SystemExit(1 if problems else 0)


if __name__ == "__main__":
    main()
