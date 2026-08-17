from __future__ import annotations

import io
from dataclasses import dataclass

from pypdf import PdfReader


@dataclass
class PageText:
    """Text extracted from a single page."""

    page: int  # 1-based page number
    text: str


SUPPORTED_EXTENSIONS = {".pdf", ".txt"}


class UnsupportedFileTypeError(Exception):
    pass


class EmptyPdfError(Exception):
    pass


def extract_pages(filename: str, content: bytes) -> list[PageText]:
    """Detect file type and return one PageText per page.

    PDF -> text is pulled per page with pypdf so we can attribute
    chunks to specific pages later (source attribution).
    TXT -> the whole file is treated as a single 'page'.
    """
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext == "pdf":
        return _extract_pdf_pages(content)
    if ext == "txt":
        text = content.decode("utf-8", errors="replace")
        return [PageText(page=1, text=text)]
    raise UnsupportedFileTypeError(
        f"Unsupported file type '.{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
    )


def _extract_pdf_pages(content: bytes) -> list[PageText]:
    reader = PdfReader(io.BytesIO(content))
    pages: list[PageText] = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        pages.append(PageText(page=i, text=text))

    if not any(p.text.strip() for p in pages):
        raise EmptyPdfError(
            "No extractable text found. This looks like a scanned/image-only PDF; "
            "OCR is not supported in this version."
        )
    return pages