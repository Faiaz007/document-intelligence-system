from __future__ import annotations

import uuid
from dataclasses import dataclass

from app.services.document_parser import PageText

# Separation markers, best (paragraph) to worst (single space).
# The chunker searches backward for these so chunks end on natural boundaries.
_BREAK_MARKERS = ("\n\n", ". ", "? ", "! ", "; ", ", ")

_BACKTRACK_WINDOW = 100  # how far back we look for a boundary


@dataclass
class Chunk:
    """A fixed-size, overlapping slice of text plus retrieval metadata."""

    id: str
    document_id: str
    source_file: str
    page: int
    text: str
    char_start: int
    char_end: int


def chunk_pages(
    pages: list[PageText],
    document_id: str,
    source_file: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> list[Chunk]:
    """Chunk each page separately so a chunk never spans two pages.

    Chunking per page makes page attribution exact (a chunk is always fully
    on one page), at the cost of cutting mid-sentence at page boundaries --
    which the overlap window mitigates.
    """
    chunks: list[Chunk] = []
    for page in pages:
        chunks.extend(
            _chunk_one_page(
                page,
                document_id,
                source_file,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )
    return chunks


def _chunk_one_page(
    page: PageText,
    document_id: str,
    source_file: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[Chunk]:
    text = page.text
    chunks: list[Chunk] = []
    start = 0
    n = len(text)

    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            end = _find_break(text, end)

        piece = text[start:end].strip()
        if piece:
            chunks.append(
                Chunk(
                    id=uuid.uuid4().hex[:12],
                    document_id=document_id,
                    source_file=source_file,
                    page=page.page,
                    text=piece,
                    char_start=start,
                    char_end=end,
                )
            )

        if end >= n:
            break

        # Slide forward by chunk_size minus overlap. The overlap keeps the
        # sentence/text near the cut visible to retrieval from both sides.
        start = max(end - chunk_overlap, start + 1)

    return chunks


def _find_break(text: str, pos: int) -> int:
    """Find the last natural boundary before position `pos`.

    We scan a small window *backward* from the hard cut so the chunk stays
    within the size budget but ends at a paragraph/sentence boundary instead
    of mid-word. Scanning backward (via rfind) keeps chunks as full as
    possible while still being well-formed.
    """
    window_start = max(0, pos - _BACKTRACK_WINDOW)
    window = text[window_start:pos]

    for marker in _BREAK_MARKERS:
        idx = window.rfind(marker)
        if idx != -1:
            return window_start + idx + len(marker)

    last_space = window.rfind(" ")
    if last_space != -1:
        return window_start + last_space + 1
    return pos  # no boundary found; cut hard