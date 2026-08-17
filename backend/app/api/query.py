import json
import time
from collections.abc import AsyncIterator

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from app.services import rag
from app.schemas import QueryRequest, QueryResponse, SourceRef
from app.services.embeddings import embed_query
from app.services import retrieval
from app.state import conversations, vector_store

router = APIRouter(prefix="/api", tags=["query"])


def _run_pipeline(req: QueryRequest) -> tuple[str, list[SourceRef], float]:
    """Shared non-streaming core: rewrite -> embed -> retrieve -> answer.

    Returns (answer, sources, rewritten_question). Kept separate so the
    streaming and non-streaming endpoints share identical logic.
    """
    t0 = time.perf_counter()
    history = (
        conversations.get_messages(req.session_id) if req.session_id else []
    )

    # 1. Resolve follow-up references so retrieval sees a standalone query.
    rewritten = rag.rewrite_query(req.question, history) if history else req.question

    # 2. Embed the (possibly rewritten) query.
    qvec = embed_query(rewritten)

    # 3. Retrieve the most relevant chunks with the chosen search mode.
    results = retrieval.search(
        vector_store,
        rewritten,
        qvec,
        top_k=req.top_k,
        document_ids=req.document_ids,
        mode=req.search_mode,
    )
    if not results:
        raise HTTPException(404, "No documents indexed. Upload a document first.")

    # 4. Generate the answer grounded in the retrieved context.
    answer = rag.ask(req.question, results, history)

    sources = [
        SourceRef(
            chunk_id=r.chunk.id,
            source_file=r.chunk.source_file,
            page=r.chunk.page,
            text=r.chunk.text,
            method="+".join(r.methods),
            score=round(r.final_score, 4),
        )
        for r in results
    ]
    return answer, sources, rewritten


@router.post("/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    session_id = req.session_id or conversations.create_session()
    t0 = time.perf_counter()
    answer, sources, rewritten = _run_pipeline(req)

    conversations.add_message(session_id, "user", req.question, sources=[])
    conversations.add_message(
        session_id, "assistant", answer, sources=[s.model_dump() for s in sources]
    )

    return QueryResponse(
        answer=answer,
        sources=sources,
        session_id=session_id,
        rewritten_question=rewritten if rewritten != req.question else None,
        latency_ms=int((time.perf_counter() - t0) * 1000),
    )


@router.post("/query/stream")
async def query_stream(req: QueryRequest) -> StreamingResponse:
    session_id = req.session_id or conversations.create_session()
    t0 = time.perf_counter()

    history = conversations.get_messages(session_id)
    rewritten = rag.rewrite_query(req.question, history) if history else req.question
    qvec = embed_query(rewritten)
    results = retrieval.search(
        vector_store,
        rewritten,
        qvec,
        top_k=req.top_k,
        document_ids=req.document_ids,
        mode=req.search_mode,
    )
    if not results:
        raise HTTPException(404, "No documents indexed. Upload a document first.")

    sources = [
        SourceRef(
            chunk_id=r.chunk.id,
            source_file=r.chunk.source_file,
            page=r.chunk.page,
            text=r.chunk.text,
            method="+".join(r.methods),
            score=round(r.final_score, 4),
        )
        for r in results
    ]

    async def event_source() -> AsyncIterator[str]:
        # Emit sources first so the UI can show evidence immediately.
        yield _sse("sources", [s.model_dump() for s in sources])

        full_text: list[str] = []
        for chunk in rag.ask(req.question, results, history, stream=True):
            token = (chunk.text or "") if chunk else ""
            if token:
                full_text.append(token)
                yield _sse("token", {"text": token})

        answer = "".join(full_text)
        conversations.add_message(session_id, "user", req.question, sources=[])
        conversations.add_message(
            session_id,
            "assistant",
            answer,
            sources=[s.model_dump() for s in sources],
        )
        yield _sse("done", {"latency_ms": int((time.perf_counter() - t0) * 1000)})

    return StreamingResponse(
        event_source(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _sse(event: str, data: object) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"