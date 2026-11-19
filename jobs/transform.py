import argparse

import pandas as pd

from mlops_longterm_stock_prediction.pipeline.layout import bronze_dir, staging_dir
from mlops_longterm_stock_prediction.pipeline.transform import (
    clean_fundamentals,
    clean_prices,
)


def write_staging(df: pd.DataFrame, raw_dir: str, source: str, batch_start: str):
    out = staging_dir(raw_dir, source, batch_start)
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / f"{source}.parquet", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", required=True)
    parser.add_argument("--batch-start", required=True)
    args = parser.parse_args()

    prices = pd.read_parquet(bronze_dir(args.raw_dir, "prices", args.batch_start))
    clean = clean_prices(prices)
    write_staging(clean, args.raw_dir, "prices", args.batch_start)
    print(f"prices: {len(prices)} -> {len(clean)} rows")

    facts = pd.read_parquet(bronze_dir(args.raw_dir, "filings", args.batch_start))
    fundamentals = clean_fundamentals(facts)
    write_staging(fundamentals, args.raw_dir, "fundamentals", args.batch_start)
    print(f"fundamentals: {len(facts)} -> {len(fundamentals)} rows")
    print(fundamentals.groupby(["metric", "period"]).size().to_string())


if __name__ == "__main__":
    main()
