from __future__ import annotations

import json
import threading
import uuid
from pathlib import Path

from app.config import settings


class ConversationStore:
    """Persist multi-turn conversations per session.

    A session id is created by the client when starting a chat; every message
    is appended and saved so history survives server restarts.
    """

    def __init__(self, path: Path = settings.sessions_path) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._sessions: dict[str, list[dict]] = {}
        self._load()

    def _load(self) -> None:
        if self._path.exists():
            with open(self._path) as f:
                self._sessions = json.load(f)

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._path, "w") as f:
            json.dump(self._sessions, f, indent=2)

    def create_session(self) -> str:
        session_id = uuid.uuid4().hex[:12]
        with self._lock:
            self._sessions[session_id] = []
            self._save()
        return session_id

    def get_messages(self, session_id: str) -> list[dict]:
        with self._lock:
            return list(self._sessions.get(session_id, []))

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        sources: list[dict] | None = None,
    ) -> None:
        with self._lock:
            self._sessions.setdefault(session_id, []).append(
                {"role": role, "content": content, "sources": sources or []}
            )
            self._save()