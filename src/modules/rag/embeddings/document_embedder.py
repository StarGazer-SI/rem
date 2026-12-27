import asyncio
from loguru import logger
from typing import Any

from openai import APIConnectionError, APITimeoutError, RateLimitError
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

from clients.embedder_client import get_embedder_client
from core.runtime_config import get_runtime_config
from core.settings import settings
from modules.rag.chunkings.schema import DocumentChunk
from modules.rag.embeddings.schema import EmbeddedChunk


class DocumentEmbedder:
    """Embed DocumentChunk text into dense float vectors."""

    def __init__(
        self,
        model_name: str | None = None,
        dimensions: int | None = None,
        send_dimensions: bool | None = None,
        max_concurrency: int | None = None,
        batch_size: int | None = None,
    ):
        c_cfg = get_runtime_config().rag_chunking
        self.model_name = (
            model_name if model_name is not None else settings.EMBEDDING_MODEL_NAME
        )
        self.dimensions = (
            dimensions if dimensions is not None else settings.EMBEDDING_DIMENSIONS
        )
        self.send_dimensions = (
            send_dimensions
            if send_dimensions is not None
            else (True if dimensions is not None else settings.EMBEDDING_SEND_DIMENSIONS)
        )
        self.max_concurrency = (
            max_concurrency
            if max_concurrency is not None
            else c_cfg.embedder_max_concurrency
        )
        self.batch_size = (
            batch_size if batch_size is not None else c_cfg.embedder_batch_size
        )
        self.detected_dimensions: int | None = None

    @retry(
        retry=retry_if_exception_type(
            (
                APIConnectionError,
                APITimeoutError,
                RateLimitError,
            )
        ),
        wait=wait_random_exponential(min=1, max=20),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    async def _embed(self, texts: list[str]) -> list[list[float]] | None:
        """Idempotency embedding."""
        request_kwargs: dict[str, Any] = {
            "input": texts,
            "encoding_format": "float",
            "model": self.model_name,
        }
        if self.send_dimensions and self.dimensions is not None:
            request_kwargs["dimensions"] = self.dimensions

        embeddings = await get_embedder_client().embeddings.create(**request_kwargs)

        # Sort by index when provided; fall back to response position if a provider omits index (None)
        ordered = [
            item
            for _, item in sorted(
                enumerate(embeddings.data),
                key=lambda pair: pair[1].index if pair[1].index is not None else pair[0],
            )
        ]
        vectors = [item.embedding for item in ordered]

        for vec in vectors:
            vec_dim = len(vec)
            if self.dimensions is not None and vec_dim != self.dimensions:
                raise ValueError(
                    f"Embedding dimension mismatch for model '{self.model_name}': "
                    f"expected {self.dimensions}, got {vec_dim}."
                )
            if self.detected_dimensions is None and vec_dim > 0:
                self.detected_dimensions = vec_dim

        return vectors

    async def __call__(
        self,
        doc_chunks: list[DocumentChunk],
    ) -> list[EmbeddedChunk]:
        # Filter out chunks that have no embeddable text (e.g., uncaptioned images before VLM)
        valid_pairs: list[tuple[DocumentChunk, str]] = []
        for doc in doc_chunks:
            text = (doc.embed_text or doc.content or "").strip()
            if text:
                valid_pairs.append((doc, text))

        if not valid_pairs:
            return []

        sem = asyncio.Semaphore(self.max_concurrency)
        batches = [
            valid_pairs[i : i + self.batch_size]
            for i in range(0, len(valid_pairs), self.batch_size)
        ]

        async def _run_batch(batch: list[tuple[DocumentChunk, str]]) -> list[EmbeddedChunk]:
            try:
                text = [text for _, text in batch]
                async with sem:
                    vectors = await self._embed(text)

                    if vectors is None:
                        logger.info(f"[INFO] No embedding found: {len(batch)}")
                        return []

                return [
                    EmbeddedChunk(chunk=chunk, vectors=vector)
                    for (chunk, _), vector in zip(batch, vectors)
                ]
            except Exception as exc:
                logger.error(
                    "Internal server error. Check: {}: {}",
                    type(exc).__name__,
                    exc,
                )
                raise

        nested = await asyncio.gather(*(_run_batch(b) for b in batches))
        if nested is None:
            return []

        return [item for group in nested for item in group]

    async def embed_query(self, query: str) -> list[float]:
        """Wrapper to call priv self._embed in other module."""
        vectors = await self._embed(texts=[query])
        if not vectors:
            raise ValueError("Returned no vector embeddings for the query.")
        return vectors[0]
