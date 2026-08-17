import json
from types import SimpleNamespace

import numpy as np
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

DIM = 8


def _fake_vectors(texts):
    n = len(texts)
    return np.ones((n, DIM), dtype=np.float32) / np.sqrt(DIM)


def test_health(monkeypatch):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_upload_then_query(monkeypatch):
    # Replace Gemini calls with deterministic stand-ins.
    monkeypatch.setattr("app.api.documents.embed_documents", _fake_vectors)
    monkeypatch.setattr("app.api.query.embed_query", lambda t: np.ones(DIM, dtype=np.float32))
    monkeypatch.setattr(
        "app.services.rag.ask",
        lambda q, results, history, stream=False: (
            "The research focuses on improving retinal disease classification. [1]"
        ),
    )

    # Session lifecycle
    sid = client.post("/api/sessions").json()["session_id"]
    assert sid

    # Upload a TXT document (full ingest pipeline minus real embeddings)
    content = b"Deep learning for retinal disease classification. " * 20
    up = client.post(
        "/api/documents", files={"file": ("paper.txt", content, "text/plain")}
    )
    assert up.status_code == 200, up.text
    doc = up.json()
    assert doc["num_chunks"] > 0
    assert doc["id"]

    # The document registry lists it
    docs = client.get("/api/documents").json()
    assert any(d["id"] == doc["id"] for d in docs)

    # Query returns an answer plus cited sources
    qr = client.post(
        "/api/query",
        json={"question": "What is the research about?", "session_id": sid},
    )
    assert qr.status_code == 200, qr.text
    body = qr.json()
    assert "retinal" in body["answer"]
    assert len(body["sources"]) > 0
    assert body["sources"][0]["page"] >= 1
    assert body["session_id"] == sid

    # History is persisted on the session
    msgs = client.get(f"/api/sessions/{sid}/messages").json()
    assert msgs[0]["role"] == "user"
    assert msgs[1]["role"] == "assistant"
    assert len(msgs[1]["sources"]) > 0


def test_stream_endpoint(monkeypatch):
    monkeypatch.setattr("app.api.documents.embed_documents", _fake_vectors)
    monkeypatch.setattr("app.api.query.embed_query", lambda t: np.ones(DIM, dtype=np.float32))
    monkeypatch.setattr(
        "app.services.rag.ask",
        lambda q, results, history, stream=False: (
            (SimpleNamespace(text=w) for w in ["Hello", " ", "world!"])
            if stream
            else "Hello world!"
        ),
    )

    client.post(
        "/api/documents", files={"file": ("doc2.txt", b"Some indexed content. " * 20, "text/plain")}
    )

    with client.stream(
        "POST",
        "/api/query/stream",
        json={"question": "greet me", "session_id": client.post("/api/sessions").json()["session_id"]},
    ) as res:
        assert res.status_code == 200
        assert res.headers["content-type"].startswith("text/event-stream")
        raw = "".join(res.iter_text())

    assert "event: sources" in raw
    assert "event: token" in raw
    assert '"text": "Hello"' in raw
    assert "event: done" in raw
    json.loads([l for l in raw.splitlines() if l.startswith("data:")][0][5:])  # sources payload parses