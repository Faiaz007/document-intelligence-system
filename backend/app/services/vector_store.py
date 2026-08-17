from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import faiss
import numpy as np

from app.config import settings
from app.services.chunker import Chunk


@dataclass
class StoredChunk:
    """Chunk metadata kept in sync with a FAISS vector."""

    id: str
    document_id: str
    source_file: str
    page: int
    text: str


@dataclass
class SearchHit:
    chunk: StoredChunk
    score: float


class VectorStore:
    def __init__(
        self,
        index_path: Path = settings.index_path,
        embeddings_path: Path = settings.embeddings_path,
        metadata_path: Path = settings.metadata_path,
    ) -> None:
        self._index_path = index_path
        self._embeddings_path = embeddings_path
        self._metadata_path = metadata_path

        self._index: faiss.Index | None = None
        self._matrix: np.ndarray | None = None  # (n, d) float32, keeps rebuild capability
        self._chunks: list[StoredChunk] = []
        self._load()

    # ------------------------------------------------------------- persistence

    def _load(self) -> None:
        if not self._metadata_path.exists():
            return
        with open(self._metadata_path) as f:
            self._chunks = [StoredChunk(**c) for c in json.load(f)]
        self._matrix = np.load(self._embeddings_path) if self._embeddings_path.exists() else None
        if self._matrix is not None:
            self._rebuild_index()

    def _save(self) -> None:
        self._metadata_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._metadata_path, "w") as f:
            json.dump([asdict(c) for c in self._chunks], f, indent=2)
        if self._matrix is not None:
            np.save(self._embeddings_path, self._matrix)
            faiss.write_index(self._index, str(self._index_path))

    def _rebuild_index(self) -> None:
        dim = self._matrix.shape[1] if self._matrix is not None else 0
        self._index = faiss.IndexFlatIP(dim)
        if self._matrix is not None and len(self._matrix):
            self._index.add(self._matrix)

    # ------------------------------------------------------------------- data

    def add(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        """Insert new chunks and their vectors, then persist everything."""
        stored = [
            StoredChunk(
                id=c.id,
                document_id=c.document_id,
                source_file=c.source_file,
                page=c.page,
                text=c.text,
            )
            for c in chunks
        ]
        self._chunks.extend(stored)
        self._matrix = (
            embeddings.astype(np.float32)
            if self._matrix is None
            else np.concatenate([self._matrix, embeddings.astype(np.float32)], axis=0)
        )
        self._rebuild_index()
        self._save()

    def search(
        self,
        query_vec: np.ndarray,
        k: int,
        document_ids: list[str] | None = None,
    ) -> list[SearchHit]:
        """Cosine-search the top-k chunks, optionally restricted to documents.

        We search a wider pool (k*10) then filter, because IndexFlatIP does not
        support per-query filtering natively.
        """
        if self._index is None or self._index.ntotal == 0:
            return []

        q = np.asarray(query_vec, dtype=np.float32).reshape(1, -1)
        probe = min(max(k * 10, k), self._index.ntotal)
        scores, indices = self._index.search(q, probe)

        hits: list[SearchHit] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:  # FAISS fills unused slots with -1
                continue
            chunk = self._chunks[idx]
            if document_ids and chunk.document_id not in document_ids:
                continue
            hits.append(SearchHit(chunk=chunk, score=float(score)))
            if len(hits) >= k:
                break
        return hits

    def delete_document(self, document_id: str) -> int:
        """Drop every chunk of a document; rebuild index from the kept matrix."""
        before = len(self._chunks)
        keep = [c for c in self._chunks if c.document_id != document_id]
        removed = before - len(keep)
        if removed == 0:
            return 0

        keep_indices = [i for i, c in enumerate(self._chunks) if c.document_id != document_id]
        self._chunks = keep
        self._matrix = self._matrix[keep_indices] if keep_indices else np.zeros((0, self._matrix.shape[1]))
        self._rebuild_index()
        self._save()
        return removed

    # ------------------------------------------------------------------ views

    def chunk_count(self) -> int:
        return len(self._chunks)

    def all_chunks(self) -> list[StoredChunk]:
        return list(self._chunks)

    def document_ids(self) -> list[str]:
        return sorted({c.document_id for c in self._chunks})

    def get_chunk(self, chunk_id: str) -> StoredChunk | None:
        return next((c for c in self._chunks if c.id == chunk_id), None)