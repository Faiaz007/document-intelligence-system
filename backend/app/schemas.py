from pydantic import BaseModel, Field


class DocumentSummary(BaseModel):
    id: str
    filename: str
    pages: int
    num_chunks: int


class QueryRequest(BaseModel):
    question: str = Field(min_length=1)
    session_id: str | None = None
    document_ids: list[str] | None = None
    search_mode: str = Field(default="hybrid", pattern="^(semantic|keyword|hybrid)$")
    top_k: int = Field(default=4, ge=1, le=20)


class SourceRef(BaseModel):
    chunk_id: str
    source_file: str
    page: int
    text: str
    method: str
    score: float


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceRef]
    session_id: str
    rewritten_question: str | None = None
    latency_ms: int


class SessionCreated(BaseModel):
    session_id: str


class MessageOut(BaseModel):
    role: str
    content: str
    sources: list[SourceRef] | None = None