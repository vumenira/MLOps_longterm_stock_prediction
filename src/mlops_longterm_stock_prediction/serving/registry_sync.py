"""Mirror the Unity Catalog version that carries the serving alias into the
in-cluster registry. Runs as the init container of the ML service."""

import logging
import os
import sys
import tempfile
import time
from collections.abc import Callable

import mlflow
import requests
from mlflow.exceptions import MlflowException

from mlops_longterm_stock_prediction.serving.ml_app import (
    DEFAULT_ALIAS,
    DEFAULT_MODEL_NAME,
)

log = logging.getLogger("registry_sync")

EXPERIMENT = "serving_mirror"
COPIED_TAGS = (
    "git_commit",
    "data_version",
    "benchmark",
    "model_kind",
    "feature_version",
)
# A missing alias is RESOURCE_DOES_NOT_EXIST in Unity Catalog and
# INVALID_PARAMETER_VALUE in a local registry.
MISSING_CODES = {"RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE"}

Download = Callable[[str, str, str], str]


def find_mirrored(client: mlflow.MlflowClient, name: str, uc_version: str):
    for version in client.search_model_versions(f"name='{name}'"):
        if version.tags.get("uc_version") == uc_version:
            return version
    return None


def mirror(
    source: mlflow.MlflowClient,
    target: mlflow.MlflowClient,
    source_name: str,
    target_name: str,
    alias: str,
    download: Download,
) -> str | None:
    try:
        source_version = source.get_model_version_by_alias(source_name, alias)
    except MlflowException as error:
        if error.error_code not in MISSING_CODES:
            raise
        log.warning(
            "%s has no alias %s, nothing mirrored: %s", source_name, alias, error
        )
        return None
    uc_version = str(source_version.version)

    mirrored = find_mirrored(target, target_name, uc_version)
    if mirrored is None:
        mirrored = copy_version(
            target, source_name, target_name, source_version, download
        )
        log.info("mirrored %s v%s as v%s", source_name, uc_version, mirrored.version)
    else:
        log.info(
            "%s v%s already mirrored as v%s", source_name, uc_version, mirrored.version
        )
    target.set_registered_model_alias(target_name, alias, mirrored.version)
    return str(mirrored.version)


def copy_version(target, source_name, target_name, source_version, download):
    uc_version = str(source_version.version)
    with tempfile.TemporaryDirectory() as workdir:
        model_dir = download(source_name, uc_version, workdir)
        experiment = target.get_experiment_by_name(EXPERIMENT)
        experiment_id = (
            experiment.experiment_id
            if experiment
            else target.create_experiment(EXPERIMENT)
        )
        run = target.create_run(
            experiment_id,
            run_name=f"mirror_v{uc_version}",
            tags={"uc_name": source_name, "uc_version": uc_version},
        )
        target.log_artifacts(run.info.run_id, model_dir, "model")
        target.set_terminated(run.info.run_id)

    try:
        target.get_registered_model(target_name)
    except MlflowException:
        target.create_registered_model(target_name)
    tags = {
        **{k: v for k, v in source_version.tags.items() if k in COPIED_TAGS},
        "uc_name": source_name,
        "uc_version": uc_version,
    }
    return target.create_model_version(
        target_name,
        source=f"{run.info.artifact_uri}/model",
        run_id=run.info.run_id,
        tags=tags,
    )


def download_from(tracking_uri: str, registry_uri: str) -> Download:
    def download(name: str, version: str, workdir: str) -> str:
        return mlflow.artifacts.download_artifacts(
            artifact_uri=f"models:/{name}/{version}",
            dst_path=workdir,
            tracking_uri=tracking_uri,
            registry_uri=registry_uri,
        )

    return download


def default_uc_name() -> str:
    from databricks.sdk import WorkspaceClient

    from mlops_longterm_stock_prediction.rag.index import DEFAULT_CATALOG, dev_schema

    return f"{DEFAULT_CATALOG}.{dev_schema(WorkspaceClient())}.{DEFAULT_MODEL_NAME}"


# The init container may start before the tracking server in the same `kubectl apply`.
def wait_for_server(uri: str, timeout_s: float = 300, every_s: float = 3) -> None:
    if not uri.startswith("http"):
        return
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            if requests.get(f"{uri}/health", timeout=5).ok:
                return
        except requests.RequestException as error:
            log.info("waiting for %s: %s", uri, error)
        if time.monotonic() > deadline:
            raise TimeoutError(f"tracking server {uri} not healthy after {timeout_s}s")
        time.sleep(every_s)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    source_name = os.environ.get("UC_MODEL_NAME") or default_uc_name()
    target_name = os.environ.get("MODEL_NAME", DEFAULT_MODEL_NAME)
    alias = os.environ.get("SERVING_ALIAS", DEFAULT_ALIAS)
    source = mlflow.MlflowClient(
        tracking_uri="databricks", registry_uri="databricks-uc"
    )
    target = mlflow.MlflowClient()
    version = mirror(
        source,
        target,
        source_name,
        target_name,
        alias,
        download_from("databricks", "databricks-uc"),
    )
    print(f"{target_name}@{alias} -> {version}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
