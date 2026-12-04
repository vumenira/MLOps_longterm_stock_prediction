import copy

import numpy as np
import pandas as pd
import pytest

from mlops_longterm_stock_prediction.rag.config import index_sha, load_rag_config
from mlops_longterm_stock_prediction.rag.embedding import l2_normalize
from mlops_longterm_stock_prediction.rag.index import (
    ChunkIndex,
    StaleIndexError,
    build_chunk_table,
    read_snapshot,
    write_snapshot,
)

CONFIG = load_rag_config()


def chunks(config: dict = CONFIG) -> pd.DataFrame:
    vectors = l2_normalize(
        [[1, 0, 0], [0.8, 0.6, 0], [0, 1, 0], [0.9, 0.1, 0], [1, 0, 0]]
    )
    return pd.DataFrame(
        {
            "chunk_id": ["KO-a", "KO-b", "KO-c", "KO-d", "JNJ-a"],
            "ticker": ["KO", "KO", "KO", "KO", "JNJ"],
            "text": ["a", "b", "c", "d", "e"],
            "embedding": list(vectors),
            "index_sha": index_sha(config),
        }
    )


def test_search_orders_by_cosine_similarity():
    hits = ChunkIndex(chunks(), CONFIG).search(np.array([1.0, 0, 0]), "KO", 3)
    assert list(hits["chunk_id"]) == ["KO-a", "KO-d", "KO-b"]
    assert list(hits["rank"]) == [1, 2, 3]
    assert hits["score"].is_monotonic_decreasing


def test_search_stays_within_the_ticker():
    hits = ChunkIndex(chunks(), CONFIG).search(np.array([1.0, 0, 0]), "JNJ", 5)
    assert list(hits["chunk_id"]) == ["JNJ-a"]


def test_stale_index_is_refused():
    changed = copy.deepcopy(CONFIG)
    changed["index"]["chunk_words"] += 100
    with pytest.raises(StaleIndexError, match="different index settings"):
        ChunkIndex(chunks(), changed)


def test_top_k_change_needs_no_rebuild():
    changed = copy.deepcopy(CONFIG)
    changed["retrieval"]["top_k"] = 10
    ChunkIndex(chunks(), changed)


def test_snapshot_round_trip(tmp_path):
    path = tmp_path / "rag" / "chunks.parquet"
    write_snapshot(chunks(), path)
    index = ChunkIndex(read_snapshot(path), CONFIG)
    assert index.vectors.shape == (5, 3)
    assert np.allclose(np.linalg.norm(index.vectors, axis=1), 1.0)


def test_chunk_table_carries_document_fields_and_hash():
    document = {
        "doc_id": "KO-2025-1A",
        "ticker": "KO",
        "section": "1A",
        "accession": "0000021344-26-000001",
        "fiscal_year": "2025",
        "filing_date": "2026-02-20",
        "text": "One risk. " * 400,
    }
    table = build_chunk_table([document], CONFIG)
    assert len(table) > 1
    assert set(table["index_sha"]) == {index_sha(CONFIG)}
    assert set(table["accession"]) == {"0000021344-26-000001"}
