import re
import warnings
from dataclasses import dataclass

import requests
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
ARCHIVES_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}"


@dataclass(frozen=True)
class Filing:
    ticker: str
    cik: str
    accession: str
    filing_date: str
    report_date: str
    primary_document: str

    @property
    def url(self) -> str:
        return ARCHIVES_URL.format(
            cik=int(self.cik),
            accession=self.accession.replace("-", ""),
            document=self.primary_document,
        )

    @property
    def fiscal_year(self) -> str:
        return self.report_date[:4]


def _get(url: str, user_agent: str) -> requests.Response:
    response = requests.get(url, headers={"User-Agent": user_agent}, timeout=60)
    response.raise_for_status()
    return response


def latest_filing(ticker: str, cik: str, user_agent: str, form: str) -> Filing:
    recent = _get(SUBMISSIONS_URL.format(cik=cik), user_agent).json()["filings"][
        "recent"
    ]
    i = recent["form"].index(form)
    return Filing(
        ticker=ticker,
        cik=cik,
        accession=recent["accessionNumber"][i],
        filing_date=recent["filingDate"][i],
        report_date=recent["reportDate"][i],
        primary_document=recent["primaryDocument"][i],
    )


def download_filing(filing: Filing, user_agent: str) -> bytes:
    return _get(filing.url, user_agent).content


BLOCK_TAGS = ["p", "div", "br", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6", "table"]


# Newlines only after block elements: inline tags (links, styled spans) stay inside
# their sentence, so a cross-reference like "see Item 1A" never starts a line.
def html_to_text(html: bytes | str) -> str:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "ix:header"]):
        tag.decompose()
    for hidden in soup.select('[style*="display:none"]'):
        hidden.decompose()
    for cell in soup.find_all("td"):
        cell.append(" ")
    for block in soup.find_all(BLOCK_TAGS):
        block.append("\n")
    text = soup.get_text("")
    text = text.replace("\xa0", " ")
    lines = (re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines())
    return "\n".join(line for line in lines if line)


MAX_HEADING_CHARS = 200


class CorpusQualityError(ValueError):
    pass


def _heading_lines(lines: list[str], pattern: str) -> list[int]:
    regex = re.compile(pattern, re.IGNORECASE)
    return [
        i
        for i, line in enumerate(lines)
        if len(line) <= MAX_HEADING_CHARS and regex.match(line)
    ]


# The table of contents and running page headers also match the start heading, but
# the span from them to the next end heading is short, so the longest span is the body.
def extract_section(text: str, start: str, end: str) -> str | None:
    lines = text.splitlines()
    ends = _heading_lines(lines, end)
    best: tuple[int, int] | None = None
    for s in _heading_lines(lines, start):
        e = next((e for e in ends if e > s), None)
        if e is not None and (best is None or e - s > best[1] - best[0]):
            best = (s, e)
    if best is None:
        return None
    return "\n".join(lines[best[0] : best[1]])


def section_patterns(index_config: dict, ticker: str, section: str) -> dict:
    overrides = index_config.get("section_overrides") or {}
    return (
        overrides.get(ticker, {}).get(section)
        or index_config["section_patterns"][section]
    )


def build_documents(filing: Filing, text: str, index_config: dict) -> list[dict]:
    documents = []
    for section in index_config["sections"]:
        patterns = section_patterns(index_config, filing.ticker, section)
        body = extract_section(text, patterns["start"], patterns["end"])
        if body is None:
            continue
        documents.append(
            {
                "doc_id": f"{filing.ticker}-{filing.fiscal_year}-{section}",
                "ticker": filing.ticker,
                "cik": filing.cik,
                "section": section,
                "fiscal_year": filing.fiscal_year,
                "accession": filing.accession,
                "filing_date": filing.filing_date,
                "report_date": filing.report_date,
                "url": filing.url,
                "text": body,
                "n_words": len(body.split()),
            }
        )
    return documents


def check_corpus(documents: list[dict], index_config: dict) -> None:
    found = {(d["ticker"], d["section"]): d["n_words"] for d in documents}
    minimum = index_config["min_section_words"]
    problems = []
    for ticker in index_config["tickers"]:
        for section in index_config["sections"]:
            n_words = found.get((ticker, section))
            if n_words is None:
                problems.append(f"{ticker} Item {section}: section not found")
            elif n_words < minimum:
                problems.append(f"{ticker} Item {section}: {n_words} words < {minimum}")
    if problems:
        raise CorpusQualityError("corpus quality gate failed: " + "; ".join(problems))
