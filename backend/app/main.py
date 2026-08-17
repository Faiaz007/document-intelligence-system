from fastapi import FastAPI

from app.api import documents, query, sessions
from app.config import settings

app = FastAPI(title="Document Intelligence System")
app.include_router(documents.router)
app.include_router(query.router)
app.include_router(sessions.router)


@app.get("/")
def root() -> dict:
    return {
        "message": "Document Intelligence System API is running"
    }


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "llm_model": settings.llm_model
    }
