from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
from rank_bm25 import BM25Okapi

from app.services.vector_store import SearchHit, StoredChunk, VectorStore

_SEARCH_MODES = {"semantic", "keyword", "hybrid"}

# Minimal English stopwords so BM25 weights real content, not glue words.
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "in", "is", "it", "its", "of", "on", "or", "that", "the", "this",
    "to", "was", "were", "what", "which", "who", "with", "how", "why",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase, split on non-alphanumerics, drop stopwords."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


@dataclass
class RetrievalResult:
    chunk: StoredChunk
    final_score: float
    methods: list[str] = field(default_factory=list)
    semantic_score: float | None = None
    keyword_score: float | None = None


class BM25Index:
    """Keyword index over the current chunk corpus.

    Rebuilt lazily when the corpus changes; BM25 needs the whole corpus
    for IDF (inverse document frequency) statistics.
    """

    def __init__(self, chunks: list[StoredChunk]) -> None:
        self._chunks = chunks
        self._bm25 = BM25Okapi([tokenize(c.text) for c in chunks])

    def search(self, query: str, k: int) -> list[SearchHit]:
        scores = self._bm25.get_scores(tokenize(query))
        order = np.argsort(-scores)[:k]
        return [
            SearchHit(chunk=self._chunks[i], score=float(scores[i]))
            for i in order
            if scores[i] > 0.0
        ]


def _build_bm25(store: VectorStore) -> BM25Index:
    return BM25Index(store.all_chunks())  # same corpus the FAISS index mirrors


def search(
    store: VectorStore,
    query_text: str,
    query_vec: np.ndarray,
    top_k: int = 4,
    document_ids: list[str] | None = None,
    mode: str = "hybrid",
) -> list[RetrievalResult]:
    if mode not in _SEARCH_MODES:
        raise ValueError(f"Unknown search mode '{mode}'. Choose from {sorted(_SEARCH_MODES)}")

    semantic_hits = store.search(query_vec, top_k, document_ids=document_ids)
    keyword_hits = _build_bm25(store).search(query_text, top_k)

    if mode == "semantic":
        return _as_results(semantic_hits, method="semantic")
    if mode == "keyword":
        return _as_results(keyword_hits, method="keyword")
    return _reciprocal_rank_fusion(semantic_hits, keyword_hits, top_k)


def _as_results(hits: list[SearchHit], method: str) -> list[RetrievalResult]:
    results = []
    for hit in hits:
        if method == "semantic":
            results.append(
                RetrievalResult(
                    chunk=hit.chunk, final_score=hit.score, methods=[method],
                    semantic_score=hit.score,
                )
            )
        else:
            results.append(
                RetrievalResult(
                    chunk=hit.chunk, final_score=hit.score, methods=[method],
                    keyword_score=hit.score,
                )
            )
    return results


def _reciprocal_rank_fusion(
    semantic_hits: list[SearchHit],
    keyword_hits: list[SearchHit],
    top_k: int,
    k: int = 60,
) -> list[RetrievalResult]:
    """Combine two rankings by rank, not by raw score.

    RRF score = sum(1 / (k + rank)) across methods. Rank-based fusion is
    scale-free: cosine scores (~[0,1]) and BM25 scores (~[0,10s]) can be
    merged without normalization.
    """
    fused: dict[str, dict] = {}

    for method, hits in (("semantic", semantic_hits), ("keyword", keyword_hits)):
        for rank, hit in enumerate(hits):
            entry = fused.setdefault(
                hit.chunk.id,
                {"chunk": hit.chunk, "rrf": 0.0, "methods": [], "sem": None, "kw": None},
            )
            entry["rrf"] += 1.0 / (k + rank + 1)
            entry["methods"].append(method)
            if method == "semantic":
                entry["sem"] = hit.score
            else:
                entry["kw"] = hit.score

    ordered = sorted(fused.values(), key=lambda e: e["rrf"], reverse=True)[:top_k]
    return [
        RetrievalResult(
            chunk=e["chunk"],
            final_score=e["rrf"],
            methods=e["methods"],
            semantic_score=e["sem"],
            keyword_score=e["kw"],
        )
        for e in ordered
    ]