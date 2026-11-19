from importlib.resources import files
from pathlib import Path

import yaml


def load_config(path: str | Path | None = None) -> dict:
    if path is None:
        path = files("mlops_longterm_stock_prediction") / "configs" / "train.yml"
    return yaml.safe_load(Path(path).read_text())
