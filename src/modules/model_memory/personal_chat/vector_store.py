"""Personal Chat Qdrant Topic Bucket vector store backed by ``TopicMemoryVectorStore``."""

from core.settings import settings
from modules.model_memory.shared.vector_store import (
    SparseEncoderFn,
    TopicMemoryVectorStore,
)


class PersonalMemoryVectorStore(TopicMemoryVectorStore):
    """Per-user isolated Qdrant Topic Bucket vector store (`{prefix}_memory_{user_id}`)."""

    def __init__(self, **kwargs) -> None:
        kwargs.setdefault("collection_name_resolver", settings.user_memory_collection_name)
        kwargs.setdefault("tenant_payload_key", "user_id")
        super().__init__(**kwargs)


__all__ = ["PersonalMemoryVectorStore", "SparseEncoderFn"]
