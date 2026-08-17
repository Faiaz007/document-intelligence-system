"""Evaluation harness for the RAG pipeline.

Run from backend/:  python -m evaluation.eval
Requires GOOGLE_API_KEY. Metrics: retrieval hit@k per search mode,
answer relevance (LLM judge), hallucination/groundedness rate (LLM judge),
and latency (retrieval vs generation).
"""

from __future__ import annotations

import json
import re
import tempfile
import time
from pathlib import Path

from google.genai import types

from app.config import settings
from app.services import rag, retrieval
from app.services.ai_client import get_client
from app.services.chunker import chunk_pages
from app.services.document_parser import extract_pages
from app.services.embeddings import embed_documents, embed_query
from app.services.text_cleaner import clean_pages
from app.services.vector_store import VectorStore

SAMPLE_FILE = (
    Path(__file__).resolve().parent.parent.parent / "sample_data" / "sample_retinal_paper.txt"
)
QUESTIONS_FILE = Path(__file__).resolve().parent / "eval_questions.json"
MODES = ["semantic", "keyword", "hybrid"]

# Gemini free tier allows ~5 generate_content requests/min. We pace our own
# calls below that so the eval doesn't trip 429 rate limits. The SDK also
# retries automatically if we still hit one.
PACE_SECONDS = 12.0


def _pace() -> None:
    time.sleep(PACE_SECONDS)


def _evidence_hit(chunk_text: str, evidence: list[str]) -> bool:
    low = chunk_text.lower()
    return any(phrase.lower() in low for phrase in evidence)


def _llm_judge(prompt: str, max_tokens: int = 32) -> str:
    _pace()
    client = get_client()
    response = client.models.generate_content(
        model=settings.llm_model,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.0, max_output_tokens=max_tokens
        ),
    )
    return (response.text or "").strip()


def _rate_relevance(question: str, answer: str) -> float:
    verdict = _llm_judge(
        "Rate how well the following answer addresses the question. "
        f"Reply with a single integer 1-5 only.\n\nQ: {question}\nA: {answer}"
    )
    match = re.search(r"[1-5]", verdict)
    return float(match.group()) if match else 0.0


def _is_grounded(answer: str, context: str) -> bool:
    verdict = _llm_judge(
        "Is every factual claim in the answer fully supported by the given "
        f"context? Reply YES or NO only.\n\nCONTEXT:\n{context}\n\nANSWER:\n{answer}"
    )
    return "YES" in verdict.upper()


def main() -> None:
    questions = json.loads(QUESTIONS_FILE.read_text())

    content = SAMPLE_FILE.read_bytes()
    pages = clean_pages(extract_pages(SAMPLE_FILE.name, content))
    chunks = chunk_pages(
        pages,
        document_id="eval-sample",
        source_file=SAMPLE_FILE.name,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    vectors = embed_documents([c.text for c in chunks])
    print(f"Indexed sample: {len(chunks)} chunks from {len(pages)} pages\n")

    with tempfile.TemporaryDirectory() as tmp:
        store = VectorStore(
            index_path=Path(tmp) / "i.bin",
            embeddings_path=Path(tmp) / "e.npy",
            metadata_path=Path(tmp) / "c.json",
        )
        store.add(chunks, vectors)

        per_mode_hits = {m: 0 for m in MODES}
        relevance_scores: list[float] = []
        grounded_flags: list[bool] = []
        retrieval_ms: list[float] = []
        generation_ms: list[float] = []

        for item in questions:
            q = item["question"]
            qvec = embed_query(q)

            for mode in MODES:
                t0 = time.perf_counter()
                results = retrieval.search(store, q, qvec, top_k=4, mode=mode)
                retrieval_ms.append((time.perf_counter() - t0) * 1000)
                if any(_evidence_hit(r.chunk.text, item["evidence"]) for r in results):
                    per_mode_hits[mode] += 1

            # Generate one answer per question using the hybrid retrieval.
            hybrid = retrieval.search(store, q, qvec, top_k=4, mode="hybrid")
            t1 = time.perf_counter()
            _pace()
            answer = rag.ask(q, hybrid, history=[])
            generation_ms.append((time.perf_counter() - t1) * 1000)

            context = rag.build_context(hybrid)
            relevance_scores.append(_rate_relevance(q, answer))
            grounded_flags.append(_is_grounded(answer, context))
            print(f"[{q[:60]}] relevance={relevance_scores[-1]:.1f} "
                  f"grounded={grounded_flags[-1]}")

        n = len(questions)
        report = {
            "num_questions": n,
            "retrieval_hit@4": {m: round(hits / n, 3) for m, hits in per_mode_hits.items()},
            "avg_answer_relevance_1_5": round(sum(relevance_scores) / n, 2),
            "hallucination_rate": round(1 - sum(grounded_flags) / n, 3),
            "avg_retrieval_ms": round(sum(retrieval_ms) / len(retrieval_ms), 1),
            "avg_generation_ms": round(sum(generation_ms) / n, 1),
        }

        print("\n===== REPORT =====")
        print(json.dumps(report, indent=2))
        Path("evaluation/report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()