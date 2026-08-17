from __future__ import annotations

import numpy as np
from google.genai import types

from app.config import settings
from app.services.ai_client import get_client


def embed_documents(texts: list[str]) -> np.ndarray:
    """Embed document chunks (shape: n x embedding_dim, float32, unit-normed)."""
    return _embed(texts, task_type="RETRIEVAL_DOCUMENT")


def embed_query(text: str) -> np.ndarray:
    """Embed a search query (shape: embedding_dim, float32, unit-normed)."""
    return _embed([text], task_type="RETRIEVAL_QUERY")[0]


def _embed(texts: list[str], task_type: str, batch_size: int = 64) -> np.ndarray:
    if not texts:
        return np.zeros((0, settings.embedding_dim), dtype=np.float32)

    client = get_client()
    vectors: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = client.models.embed_content(
            model=settings.embedding_model,
            contents=batch,
            config=types.EmbedContentConfig(
                output_dimensionality=settings.embedding_dim,
                task_type=task_type,
            ),
        )
        vectors.extend(list(embedding.values) for embedding in response.embeddings)

    arr = np.asarray(vectors, dtype=np.float32)
    return _normalize(arr)


def _normalize(arr: np.ndarray) -> np.ndarray:
    """Unit-normalize rows so FAISS inner product == cosine similarity."""
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0  # avoid divide-by-zero on empty vectors
    return arr / norms