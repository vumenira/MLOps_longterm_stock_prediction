import pandas as pd
import yfinance

PRICE_COLUMNS = [
    "ticker",
    "date",
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume",
]


def fetch_prices(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Daily prices for [start, end), one row per (ticker, date)."""
    raw = yfinance.download(
        tickers,
        start=start,
        end=end,
        group_by="ticker",
        auto_adjust=False,
        actions=False,
        progress=False,
        multi_level_index=True,
    )

    long = (
        raw.stack(level="Ticker", future_stack=True)
        .reset_index()
        .rename(columns=lambda c: c.lower().replace(" ", "_"))
        # yfinance does not raise for an unknown ticker, it returns rows of NaN.
        .dropna(subset=["close"])
    )
    long.columns.name = None
    long["volume"] = long["volume"].astype("int64")

    return long[PRICE_COLUMNS].sort_values(["ticker", "date"]).reset_index(drop=True)


if __name__ == "__main__":
    df = fetch_prices(
        ["AAPL", "MSFT", "^GSPC", "NOTATICKER"], "2026-10-01", "2026-11-01"
    )
    print(df)
    print(df.groupby("ticker").size())
