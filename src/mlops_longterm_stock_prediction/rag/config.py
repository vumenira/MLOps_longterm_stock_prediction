import hashlib
from importlib.resources import files
from pathlib import Path

import yaml


def load_rag_config(path: str | Path | None = None) -> dict:
    if path is None:
        path = files("mlops_longterm_stock_prediction") / "configs" / "rag.yml"
    return yaml.safe_load(Path(path).read_text())


def _sha(obj) -> str:
    text = yaml.safe_dump(obj, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def index_sha(config: dict) -> str:
    return _sha(config["index"])


def config_sha(config: dict) -> str:
    return _sha(config)
