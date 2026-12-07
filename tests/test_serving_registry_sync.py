import mlflow
import pytest

from mlops_longterm_stock_prediction.serving.registry_sync import download_from, mirror

UC_NAME = "stocks.dev_gold.excess_return_quantiles"
NAME = "excess_return_quantiles"
LINEAGE = {
    "git_commit": "abc123",
    "data_version": "gold.features@v10",
    "benchmark": "SPY",
    "model_kind": "baseline_momentum",
}


@pytest.fixture
def registries(tmp_path, monkeypatch, log_tiny_baseline):
    monkeypatch.chdir(tmp_path)
    source_uri = f"sqlite:///{tmp_path / 'source.db'}"
    target_uri = f"sqlite:///{tmp_path / 'target.db'}"
    mlflow.set_tracking_uri(source_uri)
    mlflow.set_registry_uri(source_uri)
    log_tiny_baseline(UC_NAME, LINEAGE)
    version = log_tiny_baseline(UC_NAME, LINEAGE | {"git_commit": "def456"})
    source = mlflow.MlflowClient(tracking_uri=source_uri, registry_uri=source_uri)
    source.set_registered_model_alias(UC_NAME, "champion", version)
    mlflow.set_tracking_uri(None)
    mlflow.set_registry_uri(None)

    downloads = []
    download = download_from(source_uri, source_uri)

    def counting_download(name, version, workdir):
        downloads.append((name, version))
        return download(name, version, workdir)

    target = mlflow.MlflowClient(tracking_uri=target_uri, registry_uri=target_uri)
    yield source, target, counting_download, downloads, target_uri


def test_first_sync_copies_the_version_tags_and_alias(registries):
    source, target, download, downloads, target_uri = registries

    version = mirror(source, target, UC_NAME, NAME, "champion", download)

    mirrored = target.get_model_version_by_alias(NAME, "champion")
    assert str(mirrored.version) == version == "1"
    assert mirrored.tags["uc_version"] == "2"
    assert mirrored.tags["uc_name"] == UC_NAME
    assert mirrored.tags["git_commit"] == "def456"
    assert mirrored.tags["benchmark"] == "SPY"
    assert downloads == [(UC_NAME, "2")]

    mlflow.set_tracking_uri(target_uri)
    mlflow.set_registry_uri(target_uri)
    try:
        model = mlflow.pyfunc.load_model(f"models:/{NAME}@champion")
        assert "q0.1" in model.predict(model.input_example).columns
    finally:
        mlflow.set_tracking_uri(None)
        mlflow.set_registry_uri(None)


def test_second_sync_downloads_nothing(registries):
    source, target, download, downloads, _ = registries
    mirror(source, target, UC_NAME, NAME, "champion", download)

    version = mirror(source, target, UC_NAME, NAME, "champion", download)

    assert version == "1"
    assert len(downloads) == 1
    assert len(target.search_model_versions(f"name='{NAME}'")) == 1


def test_promotion_mirrors_the_new_version_and_moves_the_alias(registries):
    source, target, download, _, _ = registries
    mirror(source, target, UC_NAME, NAME, "champion", download)
    source.set_registered_model_alias(UC_NAME, "champion", "1")

    version = mirror(source, target, UC_NAME, NAME, "champion", download)

    assert version == "2"
    assert target.get_model_version_by_alias(NAME, "champion").tags["uc_version"] == "1"


def test_missing_alias_mirrors_nothing(registries, caplog):
    source, target, download, downloads, _ = registries

    assert mirror(source, target, UC_NAME, NAME, "missing", download) is None
    assert downloads == []
    assert "has no alias missing" in caplog.text
