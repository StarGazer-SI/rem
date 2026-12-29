from typing import Any

from fastembed.sparse.sparse_text_embedding import SparseTextEmbedding
from llama_index.core.schema import TextNode, NodeRelationship, RelatedNodeInfo
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client.http.models import PayloadSchemaType
from core.settings import settings
from modules.rag.embeddings.schema import EmbeddedChunk
import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)
from clients.qdrant_client import qdrant_client
from loguru import logger

# Exclude non-lexical metadata from BM25 sparse encoding (keep `path` for section keywords).
_EXCLUDED_EMBED_METADATA_KEYS: tuple[str, ...] = (
    "source",
    "page",
    "parent_id",
    "prev_id",
    "next_id",
    "content_hash",
    "chunk_type",
    "embed_text",
    "document_id",
    "asset_metadata",
    "user_id",
)

# Exclude internal graph/hash IDs and duplicate `embed_text` from LLM context.
_EXCLUDED_LLM_METADATA_KEYS: tuple[str, ...] = (
    "parent_id",
    "prev_id",
    "next_id",
    "content_hash",
    "embed_text",
    "document_id",
    "user_id",
)

_sparse_model_cache: dict[tuple[str, str | None], SparseTextEmbedding] = {}


def clear_sparse_model_cache() -> None:
    """Clear cached FastEmbed sparse models (useful for tests)."""
    _sparse_model_cache.clear()


def _get_sparse_model(model_name: str) -> SparseTextEmbedding:
    """Lazily initialize and cache a FastEmbed sparse model per (model_name, cache_dir)."""
    cache_dir = (settings.FASTEMBED_CACHE_PATH or "").strip() or None
    cache_key = (model_name, cache_dir)
    model = _sparse_model_cache.get(cache_key)
    if model is None:
        kwargs: dict[str, Any] = {"model_name": model_name}
        if cache_dir is not None:
            kwargs["cache_dir"] = cache_dir
        model = SparseTextEmbedding(**kwargs)
        _sparse_model_cache[cache_key] = model
    return model


def _build_bm25_encoders(model_name: str):
    """Return (sparse_doc_fn, sparse_query_fn) using embed() for docs and query_embed() for queries."""
    model = _get_sparse_model(model_name)

    def _encode_docs(texts: list[str]) -> tuple[list[list[int]], list[list[float]]]:
        if not texts:
            return [], []
        embeddings = list(model.embed(texts))
        return (
            [emb.indices.tolist() for emb in embeddings],
            [emb.values.tolist() for emb in embeddings],
        )

    def _encode_queries(texts: list[str]) -> tuple[list[list[int]], list[list[float]]]:
        if not texts:
            return [], []
        embeddings = list(model.query_embed(texts))
        return (
            [emb.indices.tolist() for emb in embeddings],
            [emb.values.tolist() for emb in embeddings],
        )

    return _encode_docs, _encode_queries


class DocumentVectorStore:
    def __init__(
        self,
        vector_name: str,
        collection_name: str,
        text_key: str = "content",
        sparse_vector_name: str = "bm25",
        sparse_model_name: str | None = None,
        enable_hybrid: bool | None = None,
    ):
        cleaned_collection = collection_name.strip() if isinstance(collection_name, str) else ""
        if not cleaned_collection:
            raise ValueError("collection_name must be a non-empty string.")
        self.collection_name = cleaned_collection
        self.enable_hybrid = (
            enable_hybrid if enable_hybrid is not None else settings.SPARSE_ENABLED
        )
        self.sparse_model_name = (
            sparse_model_name
            if sparse_model_name is not None
            else settings.SPARSE_MODEL_NAME
        )
        self.payload_indexes = [
            {"field_name": "document_id", "field_schema": PayloadSchemaType.UUID},
            {"field_name": "chunk_type", "field_schema": PayloadSchemaType.KEYWORD},
            {"field_name": "content_hash", "field_schema": PayloadSchemaType.KEYWORD},
        ]
        store_kwargs: dict[str, Any] = {
            "aclient": qdrant_client(),
            "collection_name": self.collection_name,
            "dense_vector_name": vector_name,
            "text_key": text_key,
            "payload_indexes": self.payload_indexes,
            "enable_hybrid": self.enable_hybrid,
        }
        if self.enable_hybrid:
            sparse_doc_fn, sparse_query_fn = _build_bm25_encoders(
                self.sparse_model_name
            )
            store_kwargs.update(
                {
                    "sparse_vector_name": sparse_vector_name,
                    "fastembed_sparse_model": self.sparse_model_name,
                    "sparse_doc_fn": sparse_doc_fn,
                    "sparse_query_fn": sparse_query_fn,
                }
            )
        self.vector_store = QdrantVectorStore(**store_kwargs)
        
        
    def _to_node(self, document: EmbeddedChunk) -> TextNode:
        """Construct text node to store."""
        chunk = document.chunk
        metadata = document.chunk.metadata.model_dump(mode="json")
        if metadata.get("user_id") is None:
            metadata.pop("user_id", None)
        metadata["chunk_type"] = chunk.type
        metadata["embed_text"] = chunk.embed_text
        metadata["document_id"] = str(chunk.document_id) # to trace document origin
        if chunk.asset_metadata is not None:
            metadata["asset_metadata"] = chunk.asset_metadata.model_dump(mode="json")
        
        # Map chunk links to LlamaIndex native relationships.
        # SOURCE sets TextNode.ref_doc_id so QdrantVectorStore preserves top-level `document_id`.
        relationships = {
            NodeRelationship.SOURCE: RelatedNodeInfo(node_id=str(chunk.document_id)),
        }
        if chunk.metadata.parent_id:
            relationships[NodeRelationship.PARENT] = RelatedNodeInfo(node_id=str(chunk.metadata.parent_id))
        if chunk.metadata.prev_id:
            relationships[NodeRelationship.PREVIOUS] = RelatedNodeInfo(node_id=str(chunk.metadata.prev_id))
        if chunk.metadata.next_id:
            relationships[NodeRelationship.NEXT] = RelatedNodeInfo(node_id=str(chunk.metadata.next_id))
            
        # convert chunks into nodes
        return TextNode(
            id_=str(chunk.id),
            embedding=document.vectors,
            text=chunk.content or chunk.embed_text or "",
            metadata=metadata,
            excluded_embed_metadata_keys=list(_EXCLUDED_EMBED_METADATA_KEYS),
            excluded_llm_metadata_keys=list(_EXCLUDED_LLM_METADATA_KEYS),
            relationships=relationships,
        )
        
        
    @retry(
        retry=retry_if_exception_type((
            httpx.TimeoutException,
            httpx.NetworkError,
            ConnectionError
        )),
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=2, max=10),  # Waits 2s, 4s, 8s
        reraise=True,
    )
    async def upsert(self, embedded_chunks: list[EmbeddedChunk]) -> None :
        if embedded_chunks is None:
            logger.info("[INFO] Nothing to store.")
            return 
        try:
            """Upsert document chunk with their vector embeddings."""
            nodes = [self._to_node(emb) for emb in embedded_chunks]            
            await self.vector_store.async_add(nodes)
            logger.info(f"[INFO] Vector database upserted {len(nodes)} nodes for in collection={self.collection_name}")
        except Exception as exc:
            logger.error(
                "Upsert of embedded documents failed. Check: {}: {}",
                type(exc).__name__,
                exc,
            )
            raise

    async def ensure_payload_indexes(self) -> None:
        """Idempotently ensure payload indexes exist on pre-existing collections."""
        client = qdrant_client()
        if not await client.collection_exists(self.collection_name):
            return
        for idx in self.payload_indexes:
            await client.create_payload_index(
                collection_name=self.collection_name,
                field_name=idx["field_name"],
                field_schema=idx["field_schema"],
            )
