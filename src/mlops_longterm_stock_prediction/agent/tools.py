import json
import math
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from pathlib import Path

import pandas as pd
import requests

from mlops_longterm_stock_prediction.features.build import FEATURES

QUANTILE_KEYS = ("q0.1", "q0.25", "q0.5", "q0.75", "q0.9")
FAULT_KINDS = ("transient", "permanent")


class ToolError(Exception):
    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


def error(kind: str, message: str, injected: bool = False) -> dict:
    body = {"kind": kind, "message": message}
    if injected:
        body["injected"] = True
    return {"error": body}


def _feature_properties() -> dict:
    return {
        name: {"type": ["string", "null"] if name == "sector" else ["number", "null"]}
        for name in FEATURES
    }


# The 13 features are listed one by one: with a bare `object` schema the model
# sent `features: {}` in the spike (task 1.1), with them it copies all 13.
SCHEMAS = {
    "retrieve": {
        "description": "Search the latest 10-K of a company (risk factors and "
        "MD&A) and return the top-k chunks with their ids, sections and scores.",
        "parameters": {
            "type": "object",
            "properties": {
                "ticker": {"type": "string"},
                "query": {"type": "string"},
                "k": {"type": "integer", "minimum": 1, "maximum": 10},
            },
            "required": ["ticker", "query"],
        },
    },
    "get_features": {
        "description": "Return the latest feature row of a ticker: its as_of date "
        "and the 13 model features, with the snapshot's export date and version.",
        "parameters": {
            "type": "object",
            "properties": {"ticker": {"type": "string"}},
            "required": ["ticker"],
        },
    },
    "predict": {
        "description": "Forecast the 6-month excess return of a ticker as "
        "quantiles q0.1..q0.9. Pass as_of and the 13 features exactly as "
        "get_features returned them.",
        "parameters": {
            "type": "object",
            "properties": {
                "ticker": {"type": "string"},
                "as_of": {"type": "string"},
                "features": {
                    "type": "object",
                    "properties": _feature_properties(),
                    "required": FEATURES,
                },
            },
            "required": ["ticker", "as_of", "features"],
        },
    },
    "final_answer": {
        "description": "End the run with the answer for the analyst.",
        "parameters": {
            "type": "object",
            "properties": {
                "status": {
                    "type": "string",
                    "enum": ["answered", "cannot_answer", "refused"],
                },
                "answer": {"type": "string"},
                "cited_chunks": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["status", "answer", "cited_chunks"],
        },
    },
}


def tool_schemas(names) -> list[dict]:
    return [
        {"type": "function", "function": {"name": name, **SCHEMAS[name]}}
        for name in names
    ]


def parse_faults(specs) -> dict[str, str]:
    faults = {}
    for spec in specs or []:
        name, _, kind = spec.partition(":")
        kind = kind or "transient"
        if (
            name not in ("retrieve", "get_features", "predict")
            or kind not in FAULT_KINDS
        ):
            raise ValueError(f"bad fault {spec!r}: use <tool>:transient|permanent")
        faults[name] = kind
    return faults


def _same(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-9)


class Tools:
    def __init__(self, config: dict, faults: dict | None = None, http=requests):
        tools = config["tools"]
        self.timeouts = tools["timeouts_s"]
        self.ml_url = tools["ml_url"].rstrip("/")
        self.llm_url = tools["llm_url"].rstrip("/")
        self.features_dir = Path(tools["features_dir"])
        self.faults = faults or {}
        self.http = http
        self._snapshot: tuple[pd.DataFrame, dict] | None = None

    def call(self, name: str, args: dict) -> dict:
        if name in self.faults:
            kind = self.faults[name]
            code = "503" if kind == "transient" else "422"
            return error(kind, f"{code} injected fault", injected=True)
        handler = getattr(self, f"_{name}")
        try:
            return {"result": handler(**args)}
        except ToolError as failure:
            return error(failure.kind, str(failure))
        except TypeError as failure:
            return error("permanent", f"bad arguments for {name}: {failure}")

    def _post(self, service: str, url: str, body: dict, timeout: float) -> dict:
        try:
            response = self.http.post(url, json=body, timeout=timeout)
        except requests.Timeout as failure:
            raise ToolError(
                "transient", f"{service} timed out after {timeout:g}s"
            ) from failure
        except requests.RequestException as failure:
            raise ToolError(
                "transient", f"{service} unreachable at {url}: {failure}"
            ) from failure
        if response.status_code >= 500:
            raise ToolError(
                "transient", f"{service} {response.status_code}: {_detail(response)}"
            )
        if response.status_code >= 400:
            raise ToolError(
                "permanent", f"{service} {response.status_code}: {_detail(response)}"
            )
        return response.json()

    def _retrieve(self, ticker: str, query: str, k: int | None = None) -> dict:
        body = {"ticker": ticker.strip().upper(), "query": query}
        if k is not None:
            body["k"] = int(k)
        reply = self._post(
            "llm-service",
            f"{self.llm_url}/retrieve",
            body,
            self.timeouts["retrieve"],
        )
        return {
            "ticker": reply["ticker"],
            "index_sha": reply["index_sha"],
            "chunks": reply["chunks"],
        }

    def snapshot(self) -> tuple[pd.DataFrame, dict]:
        if self._snapshot is None:
            parquet = self.features_dir / "features.parquet"
            meta = self.features_dir / "features.json"
            if not parquet.exists() or not meta.exists():
                raise ToolError(
                    "permanent",
                    f"feature snapshot {parquet} is missing: run `make export-features`",
                )
            frame = pd.read_parquet(parquet).set_index("ticker")
            self._snapshot = (frame, json.loads(meta.read_text()))
        return self._snapshot

    def snapshot_row(self, ticker: str) -> tuple[str, dict, dict]:
        frame, meta = self.snapshot()
        if ticker not in frame.index:
            raise ToolError(
                "permanent",
                f"unknown ticker {ticker}: the feature snapshot has "
                f"{len(frame)} tickers",
            )
        row = frame.loc[ticker]
        features = {}
        for name in FEATURES:
            value = row[name]
            if pd.isna(value):
                features[name] = None
            else:
                features[name] = str(value) if name == "sector" else float(value)
        return str(row["as_of"]), features, meta

    def _get_features(self, ticker: str) -> dict:
        ticker = ticker.strip().upper()
        timeout = self.timeouts["get_features"]
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(self.snapshot_row, ticker)
            try:
                as_of, features, meta = future.result(timeout=timeout)
            except FutureTimeout as failure:
                raise ToolError(
                    "transient", f"get_features timed out after {timeout:g}s"
                ) from failure
        return {
            "ticker": ticker,
            "as_of": as_of,
            "features": features,
            "exported_at": meta["exported_at"],
            "data_version": meta["data_version"],
        }

    def features_match_snapshot(
        self, ticker: str, as_of: str, features: dict
    ) -> tuple[bool | None, list[str]]:
        try:
            snap_as_of, snap, _ = self.snapshot_row(ticker)
        except ToolError:
            return None, []
        mismatched = [
            name for name in FEATURES if not _same(features.get(name), snap[name])
        ]
        if as_of != snap_as_of:
            mismatched.insert(0, "as_of")
        return not mismatched, mismatched

    def _predict(self, ticker: str, as_of: str, features: dict) -> dict:
        ticker = ticker.strip().upper()
        reply = self._post(
            "ml-service",
            f"{self.ml_url}/predict",
            {"rows": [{"ticker": ticker, "as_of": as_of, "features": features}]},
            self.timeouts["predict"],
        )
        prediction = reply["predictions"][0]
        model = reply["model"]
        match, mismatched = self.features_match_snapshot(ticker, as_of, features)
        result = {
            "ticker": ticker,
            "as_of": prediction["as_of"],
            "quantiles": {key: prediction[key] for key in QUANTILE_KEYS},
            "model": {
                "name": model["name"],
                "version": model["version"],
                "alias": model["alias"],
                "uc_version": model.get("uc_version"),
            },
            "features_match_snapshot": match,
        }
        if mismatched:
            result["mismatched_features"] = mismatched
        return result


def _detail(response) -> str:
    try:
        detail = response.json().get("detail", response.text)
    except ValueError:
        detail = response.text
    if not isinstance(detail, str):
        detail = json.dumps(detail)
    return detail[:500]
