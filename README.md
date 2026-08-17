# Document Intelligence System

A small Retrieval-Augmented Generation (RAG) app: upload a PDF/TXT, index it,
ask questions, and get answers with **cited source chunks**.

## How it works

```
Upload → extract text (pypdf) → clean → chunk (500 chars, 100 overlap, page-tagged)
       → embed (Gemini) → FAISS index (+ persisted to data/)

Question → rewrite (if follow-up) → embed → retrieve
         → semantic (FAISS) + keyword (BM25) → RRF fusion
         → LLM answer grounded in the retrieved context
         → answer + source chunks (streamed via SSE)
```

## Stack

- **Backend:** Python + FastAPI
- **AI/ML:** Gemini API (`gemini-3.5-flash`, `gemini-embedding-001`)
- **Vector DB:** FAISS (with BM25 keyword search + RRF hybrid fusion)
- **Frontend:** React + Vite
- **Docker:** docker-compose (Bonus)

## Prerequisites

- Python 3.12, Node 24 (or Docker)
- A Gemini API key: https://aistudio.google.com/apikey

> **Free-tier note:** `gemini-3.5-flash` is limited to ~5 requests/minute on the
> free tier. The app works fine for interactive Q&A; the evaluation harness
> deliberately paces its calls (12s apart) to stay within this limit.

## Run locally (no Docker)

```bash
cp .env.example .env        # then add your GOOGLE_API_KEY

# Backend  -> http://localhost:8000  (Swagger at /docs)
cd backend
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000

# Frontend -> http://localhost:5173 (separate terminal)
cd ../frontend && npm install && npm run dev
```

Open http://localhost:5173, upload `sample_data/sample_retinal_paper.pdf` (or any
PDF/TXT), then ask questions like *"What are the main objectives of this research?"*.

## Run with Docker (Bonus)

```bash
cp .env.example .env        # add GOOGLE_API_KEY
docker compose up --build   # frontend http://localhost:5173, backend :8000
```

## Tests (no API key needed — AI calls are mocked)

```bash
cd backend
source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest tests/ -q
```

## Evaluation (Bonus — needs API key)

8 predefined questions over the sample paper measuring:
retrieval **hit@k** (semantic vs keyword vs hybrid), answer **relevance**,
**hallucination rate**, and **latency**.

```bash
cd backend
source .venv/bin/activate
python -m evaluation.eval   # writes evaluation/report.json
```

## Project layout

```
backend/
  app/
    main.py                     FastAPI app
    config.py                   settings from env vars
    schemas.py                  request/response models
    state.py                    shared singletons (vector store, stores)
    api/
      documents.py              upload / list / delete (ingest pipeline)
      query.py                  /api/query + /api/query/stream (SSE)
      sessions.py               conversation memory
    services/
      document_parser.py        PDF/TXT -> page texts
      text_cleaner.py           unicode/whitespace/page-number cleanup
      chunker.py                overlapping, boundary-aware chunks (+page)
      embeddings.py             Gemini embeddings (doc vs query task types)
      ai_client.py              shared Gemini client
      vector_store.py           FAISS + metadata, persisted, rebuild-on-delete
      retrieval.py              semantic + BM25 + hybrid (RRF)
      rag.py                    prompt, hallucination guard, streaming, rewrite
      conversation.py           session history
      document_registry.py      uploaded-doc catalog
  tests/                        unit + API tests (mocked AI)
  evaluation/eval.py            RAG evaluation harness
sample_data/                    sample retinal-disease paper (TXT + PDF)
frontend/                       React + Vite SPA
```

## Bonus tasks covered

| Bonus | Where |
|-------|-------|
| Conversation memory | `rag.rewrite_query` + `conversation.py` sessions |
| Hybrid search | `retrieval.py` BM25 + RRF, 3 modes in the UI |
| Evaluation | `backend/evaluation/eval.py` + 8 questions |
| Streaming | `/api/query/stream` SSE + streaming chat UI |
| Docker | `docker-compose.yml` (nginx proxies /api, SSE-safe) |