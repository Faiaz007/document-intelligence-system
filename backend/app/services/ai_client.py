from __future__ import annotations

from google import genai

from app.config import require_api_key

_client: genai.Client | None = None


def get_client() -> genai.Client:
    """Shared Gemini client, created lazily on first use."""
    global _client
    if _client is None:
        _client = genai.Client(api_key=require_api_key())
    return _client