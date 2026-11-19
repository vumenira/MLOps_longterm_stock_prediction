import pandas as pd

from mlops_longterm_stock_prediction.ingest.filings import first_filed

QUARTER_DAYS = (80, 100)
YEAR_DAYS = (350, 380)

METRICS = {
    "RevenueFromContractWithCustomerExcludingAssessedTax": "revenue",
    "Revenues": "revenue",
    "NetIncomeLoss": "net_income",
    "StockholdersEquity": "equity",
    "EarningsPerShareDiluted": "eps_diluted",
}

FUNDAMENTAL_COLUMNS = [
    "ticker",
    "metric",
    "tag",
    "period",
    "period_start",
    "period_end",
    "value",
    "form",
    "filed",
    "accn",
]


def clean_prices(prices: pd.DataFrame) -> pd.DataFrame:
    return (
        prices.drop_duplicates(subset=["ticker", "date"], keep="last")
        .assign(date=lambda df: df["date"].dt.normalize())
        .sort_values(["ticker", "date"])
        .reset_index(drop=True)
    )


def period_type(start: pd.Series, end: pd.Series) -> pd.Series:
    days = (end - start).dt.days
    period = pd.Series(pd.NA, index=start.index, dtype="string")
    period[days.between(*QUARTER_DAYS)] = "Q"
    period[days.between(*YEAR_DAYS)] = "FY"
    period[start.isna()] = "instant"
    return period


def clean_fundamentals(facts: pd.DataFrame) -> pd.DataFrame:
    """First-filed 10-K/10-Q values; only quarters, fiscal years and balances."""
    first = first_filed(facts)
    return (
        first.assign(
            metric=first["tag"].map(METRICS),
            period=period_type(first["start"], first["end"]),
        )
        .dropna(subset=["period"])
        .rename(columns={"start": "period_start", "end": "period_end"})
        .reindex(columns=FUNDAMENTAL_COLUMNS)
        .reset_index(drop=True)
    )
