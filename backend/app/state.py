"""Shared singletons so routers all use the same stores."""

from app.services.conversation import ConversationStore
from app.services.document_registry import DocumentRegistry
from app.services.vector_store import VectorStore

vector_store = VectorStore()
documents = DocumentRegistry()
conversations = ConversationStore()