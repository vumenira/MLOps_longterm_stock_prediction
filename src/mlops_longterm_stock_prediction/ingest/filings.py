import pandas as pd
import requests

COMPANY_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"

TAGS = [
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "NetIncomeLoss",
    "StockholdersEquity",
    "EarningsPerShareDiluted",
]

FACT_COLUMNS = ["ticker", "tag", "start", "end", "value", "form", "filed", "accn"]


def fetch_company_facts(cik: str, user_agent: str) -> dict:
    response = requests.get(
        COMPANY_FACTS_URL.format(cik=cik),
        headers={"User-Agent": user_agent},
        timeout=30,
    )
    response.raise_for_status()
    return response.json()


def flatten_facts(company_facts: dict, ticker: str) -> pd.DataFrame:
    """One row per reported value of the TAGS, including every refiling of it."""
    us_gaap = company_facts["facts"].get("us-gaap", {})
    rows = [
        {"ticker": ticker, "tag": tag, **fact}
        for tag in TAGS
        if tag in us_gaap
        for facts in us_gaap[tag]["units"].values()
        for fact in facts
    ]
    df = pd.DataFrame(rows).rename(columns={"val": "value"})
    for column in ["start", "end", "filed"]:
        df[column] = pd.to_datetime(df.get(column))
    return df.reindex(columns=FACT_COLUMNS)
