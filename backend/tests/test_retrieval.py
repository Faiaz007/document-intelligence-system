import tempfile
from pathlib import Path

import numpy as np
import pytest

from app.services import retrieval
from app.services.chunker import Chunk
from app.services.vector_store import VectorStore


def _store():
    tmp = Path(tempfile.mkdtemp())
    vs = VectorStore(
        index_path=tmp / "i.bin",
        embeddings_path=tmp / "e.npy",
        metadata_path=tmp / "c.json",
    )
    texts = [
        "The CNN model achieves 92% accuracy on retinal fundus images.",
        "We use Grad-CAM heatmaps to explain model predictions.",
        "The dataset contains 3200 fundus images of diabetic retinopathy.",
        "Pizza toppings and cheese recipes are unrelated to vision.",
    ]
    chunks = [
        Chunk(id=f"c{i}", document_id="d1", source_file="paper.txt", page=i + 1,
              text=t, char_start=0, char_end=1)
        for i, t in enumerate(texts)
    ]
    vecs = np.array(
        [[1, 0, 0], [0.95, 0.1, 0], [0.1, 1, 0], [0.9, 0.1, 0]],
        dtype=np.float32,
    )
    vs.add(chunks, vecs)
    return vs


def test_tokenize_drops_stopwords():
    assert retrieval.tokenize("The CNN model of the eye") == ["cnn", "model", "eye"]


def test_semantic_ranks_by_similarity():
    vs = _store()
    q = np.array([1, 0, 0], dtype=np.float32)
    results = retrieval.search(vs, "how do models explain predictions", q, top_k=2, mode="semantic")
    assert results[0].chunk.id == "c0"
    assert results[0].semantic_score is not None


def test_keyword_finds_exact_terms():
    vs = _store()
    q = np.zeros((3,), dtype=np.float32)
    results = retrieval.search(vs, "diabetic retinopathy dataset", q, top_k=3, mode="keyword")
    assert results[0].chunk.id == "c2"
    assert results[0].keyword_score is not None


def test_hybrid_fuses_both_methods():
    vs = _store()
    q = np.array([1, 0, 0], dtype=np.float32)
    results = retrieval.search(vs, "diabetic retinopathy", q, top_k=3, mode="hybrid")
    ids = {r.chunk.id for r in results}
    assert "c2" in ids  # keyword-only match rescued by fusion
    assert any(r.methods == ["semantic"] or r.methods == ["keyword"] for r in results)


def test_unknown_mode_raises():
    vs = _store()
    with pytest.raises(ValueError):
        retrieval.search(vs, "q", np.zeros((3,)), mode="magic")