import re
from pathlib import Path

import numpy as np
import pandas as pd

from mlops_longterm_stock_prediction.rag.chunking import chunk_document
from mlops_longterm_stock_prediction.rag.config import index_sha

DOCUMENT_COLUMNS = ["accession", "fiscal_year", "filing_date"]


class StaleIndexError(RuntimeError):
    pass


def build_chunk_table(documents: list[dict], config: dict) -> pd.DataFrame:
    settings = config["index"]
    rows = []
    for document in documents:
        for chunk in chunk_document(
            document, settings["chunk_words"], settings["overlap_words"]
        ):
            rows.append({**chunk, **{c: document[c] for c in DOCUMENT_COLUMNS}})
    chunks = pd.DataFrame(rows)
    chunks["index_sha"] = index_sha(config)
    return chunks


def write_snapshot(chunks: pd.DataFrame, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    chunks.to_parquet(path, index=False)


def read_snapshot(path: str | Path) -> pd.DataFrame:
    return pd.read_parquet(path)


def check_index_sha(chunks: pd.DataFrame, config: dict) -> None:
    built_with = set(chunks["index_sha"])
    expected = index_sha(config)
    if built_with != {expected}:
        raise StaleIndexError(
            f"index was built with different index settings: index_sha "
            f"{sorted(built_with)} in the index, {expected} from the configuration; "
            f"rebuild it with `make index`"
        )


class ChunkIndex:
    def __init__(self, chunks: pd.DataFrame, config: dict):
        check_index_sha(chunks, config)
        self.chunks = chunks.reset_index(drop=True)
        self.vectors = np.vstack(self.chunks["embedding"].to_numpy()).astype(np.float32)

    # Vectors are L2-normalized, so the dot product is the cosine similarity.
    def search(
        self, query_vector: np.ndarray, ticker: str, k: int, section: str | None = None
    ) -> pd.DataFrame:
        keep = self.chunks["ticker"].to_numpy() == ticker
        if section is not None:
            keep &= self.chunks["section"].to_numpy() == section
        rows = np.flatnonzero(keep)
        scores = self.vectors[rows] @ np.asarray(query_vector, dtype=np.float32)
        order = np.argsort(-scores, kind="stable")[:k]
        hits = self.chunks.iloc[rows[order]].drop(columns="embedding").copy()
        hits["score"] = scores[order]
        hits["rank"] = np.arange(1, len(hits) + 1)
        return hits.reset_index(drop=True)


DEFAULT_CATALOG = "stocks"
LOCAL_SNAPSHOT = Path(".cache") / "rag" / "chunks.parquet"


# Matches the bundle's dev-mode schema prefix (dev_<short user name>_<layer>).
def dev_schema(workspace, layer: str = "gold") -> str:
    user = workspace.current_user.me().user_name.split("@")[0]
    short_name = re.sub(r"[^a-z0-9]", "_", user.lower())
    return f"dev_{short_name}_{layer}"


def default_snapshot_path(workspace, catalog: str = DEFAULT_CATALOG) -> str:
    return f"/Volumes/{catalog}/{dev_schema(workspace)}/rag/chunks.parquet"


# Downloads through the Files API, so reading the index uses no Databricks compute.
def download_snapshot(
    volume_path: str | None = None, local_path: Path = LOCAL_SNAPSHOT
) -> pd.DataFrame:
    from databricks.sdk import WorkspaceClient

    workspace = WorkspaceClient()
    volume_path = volume_path or default_snapshot_path(workspace)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    local_path.write_bytes(workspace.files.download(volume_path).contents.read())
    return read_snapshot(local_path)
