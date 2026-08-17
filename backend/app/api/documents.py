from fastapi import APIRouter, File, HTTPException, UploadFile

from app.config import settings
from app.schemas import DocumentSummary
from app.services.chunker import chunk_pages
from app.services.document_parser import (
    EmptyPdfError,
    UnsupportedFileTypeError,
    extract_pages,
)
from app.services.embeddings import embed_documents
from app.services.text_cleaner import clean_pages
from app.state import documents, vector_store

router = APIRouter(prefix="/api/documents", tags=["documents"])


@router.post("", response_model=DocumentSummary)
async def upload_document(file: UploadFile = File(...)) -> DocumentSummary:
    """Accept a PDF/TXT, run the full ingest pipeline, and index it."""
    try:
        content = await file.read()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, f"Could not read upload: {exc}") from exc

    try:
        pages = extract_pages(file.filename or "document.txt", content)
    except UnsupportedFileTypeError as exc:
        raise HTTPException(415, str(exc)) from exc
    except EmptyPdfError as exc:
        raise HTTPException(422, str(exc)) from exc

    cleaned = clean_pages(pages)

    # Register a doc id BEFORE chunking so the pipeline is the only place
    # that needs to know the id.
    meta = documents.add(
        filename=file.filename or "document.txt", pages=len(cleaned), num_chunks=0
    )

    chunks = chunk_pages(
        cleaned,
        document_id=meta.id,
        source_file=meta.filename,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    if not chunks:
        documents.remove(meta.id)
        raise HTTPException(422, "No text chunks could be extracted.")

    # Embed every chunk (batched internally) then push into the vector store.
    vectors = embed_documents([c.text for c in chunks])
    vector_store.add(chunks, vectors)

    # Update chunk count in the registry for display.
    documents.update_chunk_count(meta.id, len(chunks))
    return DocumentSummary(
        id=meta.id,
        filename=meta.filename,
        pages=len(cleaned),
        num_chunks=len(chunks),
    )


@router.get("", response_model=list[DocumentSummary])
def list_documents() -> list[DocumentSummary]:
    return [
        DocumentSummary(
            id=d.id, filename=d.filename, pages=d.pages, num_chunks=d.num_chunks
        )
        for d in documents.list()
    ]


@router.delete("/{document_id}")
def delete_document(document_id: str) -> dict:
    removed = vector_store.delete_document(document_id)
    documents.remove(document_id)
    return {"removed_chunks": removed}