import hashlib
import os
from importlib.resources import files
from pathlib import Path

import yaml

TEMPERATURES = ("0", "serving")


def load_agent_config(path: str | Path | None = None) -> dict:
    if path is None:
        path = files("mlops_longterm_stock_prediction") / "configs" / "agent.yml"
    config = yaml.safe_load(Path(path).read_text())
    tools = config["tools"]
    tools["ml_url"] = os.environ.get("AGENT_ML_URL", tools["ml_url"])
    tools["llm_url"] = os.environ.get("AGENT_LLM_URL", tools["llm_url"])
    return config


def agent_config_sha(config: dict) -> str:
    text = yaml.safe_dump(config, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def resolve_temperature(config: dict, value: str | float | None) -> float:
    if value is None or value == "":
        return float(config["temperature"])
    if value == "serving":
        return float(config["serving_temperature"])
    return float(value)
