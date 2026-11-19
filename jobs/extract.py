import argparse

import mlops_longterm_stock_prediction


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", required=True)
    parser.add_argument("--batch-start", required=True)
    parser.add_argument("--batch-end", required=True)
    args = parser.parse_args()

    print(f"package imported from: {mlops_longterm_stock_prediction.__file__}")
    print(f"raw_dir={args.raw_dir} batch=[{args.batch_start}, {args.batch_end})")


if __name__ == "__main__":
    main()
