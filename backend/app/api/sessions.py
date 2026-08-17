from fastapi import APIRouter, HTTPException

from app.schemas import MessageOut, SessionCreated
from app.state import conversations

router = APIRouter(prefix="/api/sessions", tags=["sessions"])


@router.post("", response_model=SessionCreated)
def create_session() -> SessionCreated:
    return SessionCreated(session_id=conversations.create_session())


@router.get("/{session_id}/messages", response_model=list[MessageOut])
def get_messages(session_id: str) -> list[MessageOut]:
    messages = conversations.get_messages(session_id)
    if not messages and session_id:
        raise HTTPException(404, "Session not found")
    return [MessageOut(**m) for m in messages]