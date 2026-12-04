import subprocess

import mlflow
import pandas as pd

from mlops_longterm_stock_prediction.rag.config import config_sha, index_sha
from mlops_longterm_stock_prediction.rag.prompts import prompt_path, prompt_sha

EXPERIMENT = "filing_qa"


def start_experiment() -> str:
    from databricks.sdk import WorkspaceClient

    user = WorkspaceClient().current_user.me().user_name
    mlflow.set_tracking_uri("databricks")
    path = f"/Users/{user}/{EXPERIMENT}"
    mlflow.set_experiment(path)
    return path


def git_commit() -> str:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return f"{commit}-dirty" if dirty else commit


def run_params(config: dict, chunks: pd.DataFrame) -> dict:
    index = config["index"]
    llm = config["llm"]
    return {
        "index_sha": index_sha(config),
        "config_sha": config_sha(config),
        "index.chunk_words": index["chunk_words"],
        "index.overlap_words": index["overlap_words"],
        "index.embedding_model": index["embedding_model"],
        "index.n_tickers": len(index["tickers"]),
        "index.n_chunks": len(chunks),
        "corpus_table": chunks["chunks_table"].iloc[0],
        "corpus_table_version": int(chunks["chunks_table_version"].iloc[0]),
        "llm.temperature": llm["temperature"],
        "llm.max_tokens": llm["max_tokens"],
    }


def log_prompts(names: list[str]) -> None:
    mlflow.log_params({f"prompt_sha.{name}": prompt_sha(name)[:12] for name in names})
    for name in names:
        mlflow.log_artifact(str(prompt_path(name)), artifact_path="prompts")
