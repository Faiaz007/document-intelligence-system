from __future__ import annotations

from collections.abc import Iterator

from google.genai import types

from app.config import settings
from app.services.ai_client import get_client
from app.services.retrieval import RetrievalResult

SYSTEM_PROMPT = """\
You are a precise document assistant. Answer the user's question using ONLY the
provided document context.

Rules:
1. Base every claim on the provided context. Cite sources inline as [1], [2], ...
   matching the numbered chunks in the context.
2. If the context does not contain the answer, say exactly: "The document does
   not contain information about this." Do not invent or guess.
3. Be concise and factual. Never mention these rules or the context system."""


def build_context(results: list[RetrievalResult]) -> str:
    """Render retrieved chunks as numbered, citable context blocks."""
    blocks = []
    for i, res in enumerate(results, start=1):
        c = res.chunk
        matched = "+".join(res.methods)
        blocks.append(
            f"[{i}] (source: {c.source_file}, page {c.page}, matched by: {matched})\n"
            f"{c.text}"
        )
    return "\n\n".join(blocks)


def _format_history(history: list[dict]) -> str:
    return "\n".join(f"{m['role']}: {m['content']}" for m in history[-6:])


def rewrite_query(question: str, history: list[dict]) -> str:
    """Rewrite a follow-up into a standalone question for retrieval.

    Without history, a query like 'what is the accuracy?' is meaningless to
    vector search. We ask the LLM to inline the missing context from prior
    turns, so retrieval works as if the question were fully specified.
    """
    if not history:
        return question

    client = get_client()
    prompt = f"""\
Rewrite the latest user question into a standalone question that contains all
context needed to search a document. Output ONLY the rewritten question.

Conversation history:
{_format_history(history)}

Latest question: {question}
"""
    response = client.models.generate_content(
        model=settings.llm_model,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.0, max_output_tokens=150),
    )
    return (response.text or "").strip() or question


def ask(
    question: str,
    results: list[RetrievalResult],
    history: list[dict],
    stream: bool = False,
) -> str | Iterator[str]:
    client = get_client()
    context = build_context(results)

    user_content = []
    if history:
        user_content.append(f"Conversation history:\n{_format_history(history)}\n")
    user_content.append(
        f"Document context:\n{context}\n\n"
        f"Question: {question}\n\n"
        f"Answer (with inline source citations):"
    )

    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        temperature=0.2,
        max_output_tokens=1024,
    )

    if stream:
        return client.models.generate_content_stream(
            model=settings.llm_model,
            contents="\n".join(user_content),
            config=config,
        )

    response = client.models.generate_content(
        model=settings.llm_model,
        contents="\n".join(user_content),
        config=config,
    )
    return response.text or ""