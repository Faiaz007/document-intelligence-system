import tempfile
from pathlib import Path

import numpy as np

from app.services.chunker import Chunk
from app.services.vector_store import VectorStore


def _store():
    tmp = Path(tempfile.mkdtemp())
    return VectorStore(
        index_path=tmp / "i.bin",
        embeddings_path=tmp / "e.npy",
        metadata_path=tmp / "c.json",
    )


def _chunk(cid, doc, text):
    return Chunk(id=cid, document_id=doc, source_file=f"{doc}.txt",
                 page=1, text=text, char_start=0, char_end=1)


def test_add_search_delete_roundtrip():
    vs = _store()
    chunks = [
        _chunk("a", "d1", "retinal disease deep learning"),
        _chunk("b", "d1", "transformer attention"),
        _chunk("c", "d2", "pizza recipes"),
    ]
    vecs = np.array([[1, 0, 0], [0.9, 0.3, 0], [0, 0, 1]], dtype=np.float32)
    vs.add(chunks, vecs)

    q = np.array([1, 0, 0], dtype=np.float32)
    top = vs.search(q, k=2)
    assert [h.chunk.id for h in top] == ["a", "b"]
    assert top[0].score > top[1].score

    # filtering
    only_d2 = vs.search(q, k=1, document_ids=["d2"])
    assert only_d2[0].chunk.id == "c"

    removed = vs.delete_document("d1")
    assert removed == 2
    assert vs.chunk_count() == 1
    assert vs.document_ids() == ["d2"]


def test_persistence_roundtrip():
    tmp = Path(tempfile.mkdtemp())
    paths = dict(
        index_path=tmp / "i.bin",
        embeddings_path=tmp / "e.npy",
        metadata_path=tmp / "c.json",
    )
    vs = VectorStore(**paths)
    vs.add([_chunk("a", "d1", "hello world")], np.array([[1.0, 0.0]], dtype=np.float32))

    reloaded = VectorStore(**paths)
    assert reloaded.chunk_count() == 1
    hit = reloaded.search(np.array([1.0, 0.0], dtype=np.float32), k=1)
    assert hit[0].chunk.id == "a"


def test_empty_store_search_returns_empty():
    vs = _store()
    assert vs.search(np.zeros((3,), dtype=np.float32), k=3) == []