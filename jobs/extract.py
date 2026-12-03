import argparse
import time
from pathlib import Path

import pandas as pd

from mlops_longterm_stock_prediction.ingest.filings import (
    fetch_company_facts,
    flatten_facts,
)
from mlops_longterm_stock_prediction.ingest.prices import fetch_prices
from mlops_longterm_stock_prediction.pipeline.layout import bronze_dir
from mlops_longterm_stock_prediction.universe import (
    BENCHMARK,
    listed_tickers,
    load_universe,
)

SEC_REQUEST_PAUSE_SECONDS = 0.2


def batch_dir(raw_dir: str, source: str, batch_start: str) -> Path:
    path = bronze_dir(raw_dir, source, batch_start)
    path.mkdir(parents=True, exist_ok=True)
    return path


def extract_prices(universe: pd.DataFrame, args: argparse.Namespace) -> None:
    tickers = [*listed_tickers(universe), BENCHMARK]
    prices = fetch_prices(tickers, args.batch_start, args.batch_end)

    out = batch_dir(args.raw_dir, "prices", args.batch_start) / "prices.parquet"
    prices.to_parquet(out, index=False)

    missing = sorted(set(tickers) - set(prices["ticker"]))
    print(f"prices: {len(prices)} rows, {prices['ticker'].nunique()} tickers -> {out}")
    print(f"prices: missing tickers: {missing or 'none'}")


def extract_filings(universe: pd.DataFrame, args: argparse.Namespace) -> None:
    frames = []
    for ticker, cik in zip(universe["ticker"], universe["cik"]):
        frames.append(
            flatten_facts(fetch_company_facts(cik, args.sec_user_agent), ticker)
        )
        time.sleep(SEC_REQUEST_PAUSE_SECONDS)
    facts = pd.concat(frames, ignore_index=True)

    in_batch = facts["filed"].between(
        args.batch_start, args.batch_end, inclusive="left"
    )
    facts = (
        facts[in_batch]
        .sort_values(["ticker", "tag", "end", "filed", "accn"])
        .reset_index(drop=True)
    )

    out = batch_dir(args.raw_dir, "filings", args.batch_start) / "facts.parquet"
    facts.to_parquet(out, index=False)
    print(f"filings: {len(facts)} rows, {facts['ticker'].nunique()} tickers -> {out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", required=True)
    parser.add_argument("--batch-start", required=True)
    parser.add_argument("--batch-end", required=True)
    parser.add_argument("--sec-user-agent", required=True)
    args = parser.parse_args()

    universe = load_universe()
    extract_prices(universe, args)
    extract_filings(universe, args)


if __name__ == "__main__":
    main()
