from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", str(BASE_DIR / "data")))


@dataclass(frozen=True)
class Settings:
    google_api_key: str = field(
        default_factory=lambda: os.getenv("GOOGLE_API_KEY", "")
    )
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "gemini-3.5-flash"))
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
    )
    embedding_dim: int = field(
        default_factory=lambda: int(os.getenv("EMBEDDING_DIM", "768"))
    )
    chunk_size: int = field(default_factory=lambda: int(os.getenv("CHUNK_SIZE", "500")))
    chunk_overlap: int = field(
        default_factory=lambda: int(os.getenv("CHUNK_OVERLAP", "100"))
    )
    top_k: int = field(default_factory=lambda: int(os.getenv("TOP_K", "4")))
    data_dir: Path = DATA_DIR
    index_path: Path = DATA_DIR / "index.bin"
    embeddings_path: Path = DATA_DIR / "embeddings.npy"
    metadata_path: Path = DATA_DIR / "chunks.json"
    docs_path: Path = DATA_DIR / "docs.json"
    sessions_path: Path = DATA_DIR / "sessions.json"


settings = Settings()


def require_api_key() -> str:
    if not settings.google_api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY is not set. Create a .env file from .env.example "
            "or export the variable before starting the server."
        )
    return settings.google_api_key