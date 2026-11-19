import pandas as pd

PRICE_SCHEMA = {
    "ticker": "object",
    "date": "datetime",
    "open": "number",
    "high": "number",
    "low": "number",
    "close": "number",
    "adj_close": "number",
    "volume": "number",
}

FACT_SCHEMA = {
    "ticker": "object",
    "tag": "object",
    "start": "datetime",
    "end": "datetime",
    "value": "number",
    "form": "object",
    "filed": "datetime",
    "accn": "object",
}

KIND_CHECKS = {
    "object": lambda s: pd.api.types.is_string_dtype(s) or s.dtype == object,
    "datetime": pd.api.types.is_datetime64_any_dtype,
    "number": pd.api.types.is_numeric_dtype,
}


class ValidationError(Exception):
    pass


def check_schema(df: pd.DataFrame, schema: dict[str, str], name: str) -> None:
    missing = sorted(set(schema) - set(df.columns))
    if missing:
        raise ValidationError(f"{name}: missing columns {missing}")
    wrong = [
        column for column, kind in schema.items() if not KIND_CHECKS[kind](df[column])
    ]
    if wrong:
        raise ValidationError(f"{name}: wrong dtypes in {wrong}: {df.dtypes.to_dict()}")


def check_not_empty(df: pd.DataFrame, name: str) -> None:
    if df.empty:
        raise ValidationError(f"{name}: batch is empty")
