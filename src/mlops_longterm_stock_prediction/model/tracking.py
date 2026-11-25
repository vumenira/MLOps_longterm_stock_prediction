import hashlib
from pathlib import Path

import mlflow
import pandas as pd
import yaml
from mlflow.models import infer_signature

import mlops_longterm_stock_prediction
from mlops_longterm_stock_prediction.features.build import FEATURES
from mlops_longterm_stock_prediction.model.pyfunc import QuantileForecaster
from mlops_longterm_stock_prediction.model.train import CONFIG_SECTION

PIP_REQUIREMENTS = [
    "pandas>=2.2",
    "numpy",
    "pyarrow>=15",
    "pyyaml",
    "scikit-learn",
    "lightgbm==4.7.0",
]
TORCH_REQUIREMENT = "torch==2.15.0"


def config_hash(config: dict) -> str:
    text = yaml.safe_dump(config, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def log_model_run(
    name: str,
    model,
    config: dict,
    metrics: dict[str, float],
    lineage: dict[str, str],
    example: pd.DataFrame,
) -> str:
    with mlflow.start_run(run_name=name) as run:
        mlflow.set_tags({"model_kind": name, **lineage})
        mlflow.log_params(
            {
                "model_kind": name,
                "config_sha": config_hash(config),
                "horizon_days": config["horizon_days"],
                "feature_version": config["feature_version"],
                **{f"split.{k}": v for k, v in config["split"].items()},
                **{
                    f"{CONFIG_SECTION[name]}.{k}": v
                    for k, v in config[CONFIG_SECTION[name]].items()
                },
            }
        )
        mlflow.log_metrics(metrics)
        mlflow.log_dict(config, "train_config.yml")

        X = example[list(getattr(model, "input_columns", FEATURES))]
        requirements = PIP_REQUIREMENTS + (
            [TORCH_REQUIREMENT] if getattr(model, "needs_history", False) else []
        )
        mlflow.pyfunc.log_model(
            name="model",
            python_model=QuantileForecaster(model),
            code_paths=[str(Path(mlops_longterm_stock_prediction.__file__).parent)],
            pip_requirements=requirements,
            signature=infer_signature(X, model.predict(X)),
            input_example=X.head(5),
        )
        return run.info.run_id


def register(run_id: str, model_name: str, lineage: dict[str, str]) -> str:
    version = mlflow.register_model(f"runs:/{run_id}/model", model_name)
    client = mlflow.MlflowClient()
    for key, value in lineage.items():
        client.set_model_version_tag(model_name, version.version, key, value)
    return version.version


def flat_metrics(results: dict, model_name: str) -> dict[str, float]:
    return {
        f"{split}_{metric}": value
        for (name, split), split_metrics in results.items()
        if name == model_name
        for metric, value in split_metrics.items()
    }
