import pandas as pd

MAX_DAILY_MOVE = 0.9
MIN_TICKER_COVERAGE = 0.8
PRICE_COLUMNS = ["open", "high", "low", "close", "adj_close"]


def check_prices(prices: pd.DataFrame, expected_tickers: list[str]) -> list[str]:
    failures = []
    if prices.empty:
        return ["prices: batch is empty"]

    nulls = prices.isna().sum()
    if nulls.any():
        failures.append(f"prices: nulls {nulls[nulls > 0].to_dict()}")

    duplicates = prices.duplicated(["ticker", "date"]).sum()
    if duplicates:
        failures.append(f"prices: {duplicates} duplicate (ticker, date) rows")

    if (prices[PRICE_COLUMNS] <= 0).any(axis=None):
        failures.append("prices: non-positive prices")
    if (prices["high"] < prices["low"]).any():
        failures.append("prices: high < low")

    failures += check_coverage(prices, expected_tickers)

    moves = (
        prices.sort_values(["ticker", "date"])
        .groupby("ticker")["adj_close"]
        .pct_change()
        .abs()
    )
    jumps = prices.loc[moves > MAX_DAILY_MOVE, ["ticker", "date"]]
    if not jumps.empty:
        failures.append(
            f"prices: daily move > {MAX_DAILY_MOVE:.0%} in {jumps.to_dict('records')}"
        )
    return failures


def check_coverage(prices: pd.DataFrame, expected_tickers: list[str]) -> list[str]:
    """Every ticker is present, is current to the batch's last trading day and has
    no large gaps. The calendar is the union of trading days in the batch, so a
    ticker listed in the middle of a long batch is not flagged."""
    failures = []
    calendar = pd.Series(sorted(prices["date"].unique()))
    spans = prices.groupby("ticker")["date"].agg(["min", "max", "size"])

    missing = sorted(set(expected_tickers) - set(spans.index))
    if missing:
        failures.append(f"prices: missing tickers {missing}")

    stale = spans[spans["max"] < calendar.iloc[-1]]
    if not stale.empty:
        failures.append(f"prices: stale tickers {stale['max'].astype(str).to_dict()}")

    expected_days = spans.apply(
        lambda r: calendar.between(r["min"], r["max"]).sum(), axis=1
    )
    gappy = spans[spans["size"] < MIN_TICKER_COVERAGE * expected_days]
    if not gappy.empty:
        failures.append(f"prices: gaps in {gappy['size'].to_dict()}")
    return failures


def check_fundamentals(fundamentals: pd.DataFrame) -> list[str]:
    failures = []
    nulls = fundamentals[["ticker", "metric", "value", "filed", "period_end"]].isna()
    if nulls.any(axis=None):
        failures.append(f"fundamentals: nulls {nulls.sum()[nulls.sum() > 0].to_dict()}")
    if (fundamentals["filed"] < fundamentals["period_end"]).any():
        failures.append("fundamentals: filed before the period ended")
    return failures
