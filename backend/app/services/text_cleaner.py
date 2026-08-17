from __future__ import annotations

import re
import unicodedata

from app.services.document_parser import PageText

_INTRA_WHITESPACE = re.compile(r"[ \t\r\f\v]+")
_PAGE_NUMBER_LINE = re.compile(r"^\s*\d{1,4}\s*$")
_EXCESSIVE_BLANKS = re.compile(r"\n{3,}")


def clean_pages(pages: list[PageText]) -> list[PageText]:
    """Apply clean_text() to every page, keeping page numbers intact."""
    cleaned_pages = []

    for p in pages:
        cleaned_text = clean_text(p.text)

        new_page = PageText(
            page=p.page,
            text=cleaned_text
        )

        cleaned_pages.append(new_page)

    return cleaned_pages


def clean_text(text: str) -> str:
    """Clean a single page of extracted text.

    Why each step matters:
    - NFKC normalizes unicode so curly quotes ' ' and ligatures (e.g. 'fi')
      become plain ASCII, which makes keyword search much more reliable.
    - Page-number lines (footers) are dropped so they never become chunks.
    - Intra-line whitespace is collapsed, but *blank lines are kept* as
      paragraph separators -- the chunker uses them to split on boundaries.
    """
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\x00", "")

    lines: list[str] = []
    for raw_line in text.split("\n"):
        line = raw_line.strip()
        if not line:
            lines.append("")  # keep paragraph break
            continue
        if _PAGE_NUMBER_LINE.match(line):
            continue  # footer page number, not content
        lines.append(_INTRA_WHITESPACE.sub(" ", line))

    cleaned = "\n".join(lines)
    cleaned = _EXCESSIVE_BLANKS.sub("\n\n", cleaned).strip()
    return cleaned