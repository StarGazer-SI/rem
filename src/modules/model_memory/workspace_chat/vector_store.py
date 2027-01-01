"""Workspace Chat Qdrant Topic Bucket vector store (`{prefix}_ws_memory_{workspace_id}`)."""

from core.settings import settings
from modules.model_memory.shared.vector_store import TopicMemoryVectorStore


class WorkspaceMemoryVectorStore(TopicMemoryVectorStore):
    """Per-workspace physically isolated Qdrant Topic Bucket vector store."""

    def __init__(self, **kwargs) -> None:
        kwargs.setdefault(
            "collection_name_resolver", settings.workspace_memory_collection_name
        )
        kwargs.setdefault("tenant_payload_key", "workspace_id")
        super().__init__(**kwargs)


__all__ = ["WorkspaceMemoryVectorStore"]
