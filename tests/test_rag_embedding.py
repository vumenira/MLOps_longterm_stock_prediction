import numpy as np
import pytest

from mlops_longterm_stock_prediction.rag.embedding import l2_normalize


def test_l2_normalize_gives_unit_vectors():
    vectors = l2_normalize([[3.0, 4.0], [0.0, 2.0]])
    assert np.allclose(vectors, [[0.6, 0.8], [0.0, 1.0]])


def test_model_embeds_similar_texts_closer():
    pytest.importorskip("sentence_transformers")
    from mlops_longterm_stock_prediction.rag.config import load_rag_config
    from mlops_longterm_stock_prediction.rag.embedding import embed

    model = load_rag_config()["index"]["embedding_model"]
    vectors = embed(
        [
            "Lawsuits over product safety could lead to large damages.",
            "Litigation about product liability may result in significant losses.",
            "The company opened new stores in several countries.",
        ],
        model,
    )
    assert vectors.shape == (3, 384)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)
    assert vectors[0] @ vectors[1] > vectors[0] @ vectors[2]
