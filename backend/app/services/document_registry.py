from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from app.config import settings


@dataclass
class DocumentMeta:
    id: str
    filename: str
    pages: int
    num_chunks: int
    uploaded_at: str


class DocumentRegistry:
    """Lightweight catalog of uploaded documents, persisted to disk."""

    def __init__(self, path: Path = settings.docs_path) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._docs: dict[str, DocumentMeta] = {}
        self._load()

    def _load(self) -> None:
        if self._path.exists():
            with open(self._path) as f:
                self._docs = {k: DocumentMeta(**v) for k, v in json.load(f).items()}

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._path, "w") as f:
            json.dump({k: asdict(v) for k, v in self._docs.items()}, f, indent=2)

    def add(self, filename: str, pages: int, num_chunks: int) -> DocumentMeta:
        meta = DocumentMeta(
            id=f"{len(self._docs) + 1:03d}",
            filename=filename,
            pages=pages,
            num_chunks=num_chunks,
            uploaded_at=datetime.now(timezone.utc).isoformat(),
        )
        with self._lock:
            self._docs[meta.id] = meta
            self._save()
        return meta

    def remove(self, document_id: str) -> bool:
        with self._lock:
            removed = self._docs.pop(document_id, None)
            if removed:
                self._save()
            return removed is not None

    def list(self) -> list[DocumentMeta]:
        with self._lock:
            return list(self._docs.values())

    def update_chunk_count(self, document_id: str, num_chunks: int) -> None:
        with self._lock:
            if document_id in self._docs:
                self._docs[document_id].num_chunks = num_chunks
                self._save()