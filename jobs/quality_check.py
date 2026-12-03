import argparse

import pandas as pd

from mlops_longterm_stock_prediction.pipeline.layout import staging_dir
from mlops_longterm_stock_prediction.pipeline.quality import (
    check_fundamentals,
    check_prices,
)
from mlops_longterm_stock_prediction.universe import (
    BENCHMARK,
    listed_tickers,
    load_universe,
)


class QualityGateFailed(Exception):
    pass


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", required=True)
    parser.add_argument("--batch-start", required=True)
    args = parser.parse_args()

    stage = lambda source: staging_dir(args.raw_dir, source, args.batch_start)
    prices = pd.read_parquet(stage("prices"))
    fundamentals = pd.read_parquet(stage("fundamentals"))

    expected = [*listed_tickers(load_universe()), BENCHMARK]
    failures = check_prices(prices, expected) + check_fundamentals(fundamentals)

    if failures:
        raise QualityGateFailed("\n".join(failures))
    print(f"quality gate passed: {len(prices)} price rows, {len(fundamentals)} facts")


if __name__ == "__main__":
    main()
