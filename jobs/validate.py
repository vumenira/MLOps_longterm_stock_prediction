import argparse

import pandas as pd

from mlops_longterm_stock_prediction.pipeline.layout import bronze_dir
from mlops_longterm_stock_prediction.pipeline.validate import (
    FACT_SCHEMA,
    PRICE_SCHEMA,
    check_not_empty,
    check_schema,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", required=True)
    parser.add_argument("--batch-start", required=True)
    args = parser.parse_args()

    prices = pd.read_parquet(bronze_dir(args.raw_dir, "prices", args.batch_start))
    check_schema(prices, PRICE_SCHEMA, "prices")
    check_not_empty(prices, "prices")

    facts = pd.read_parquet(bronze_dir(args.raw_dir, "filings", args.batch_start))
    check_schema(facts, FACT_SCHEMA, "filings")

    print(f"valid: prices {len(prices)} rows, filings {len(facts)} rows")


if __name__ == "__main__":
    main()
