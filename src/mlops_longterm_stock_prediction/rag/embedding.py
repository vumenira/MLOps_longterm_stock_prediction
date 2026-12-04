from functools import lru_cache

import numpy as np


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


# Imported lazily: sentence-transformers pulls in PyTorch, which CI does not install.
@lru_cache(maxsize=2)
def load_model(name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name, device="cpu")


def embed(texts: list[str], model_name: str, batch_size: int = 64) -> np.ndarray:
    vectors = load_model(model_name).encode(
        list(texts), batch_size=batch_size, convert_to_numpy=True
    )
    return l2_normalize(vectors)
