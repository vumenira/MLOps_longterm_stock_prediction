import argparse
from pathlib import Path

from mlops_longterm_stock_prediction.ingest.prices import fetch_prices
from mlops_longterm_stock_prediction.universe import BENCHMARK, load_universe


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", required=True)
    parser.add_argument("--batch-start", required=True)
    parser.add_argument("--batch-end", required=True)
    args = parser.parse_args()

    tickers = [*load_universe()["ticker"], BENCHMARK]
    prices = fetch_prices(tickers, args.batch_start, args.batch_end)

    out_dir = Path(args.raw_dir) / "prices" / f"batch_start={args.batch_start}"
    out_dir.mkdir(parents=True, exist_ok=True)
    prices.to_parquet(out_dir / "prices.parquet", index=False)

    missing = sorted(set(tickers) - set(prices["ticker"]))
    print(
        f"wrote {len(prices)} rows for {prices['ticker'].nunique()} tickers to {out_dir}"
    )
    print(f"missing tickers: {missing or 'none'}")


if __name__ == "__main__":
    main()
