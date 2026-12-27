import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from llama_index.core.base.embeddings.base import BaseEmbedding
from pydantic import Field

from clients.embedder_client import create_embedder_client
from core.settings import settings


def _run_sync(coro: Any) -> Any:
    """Execute an async coroutine safely whether or not an event loop is already running."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


class OpenAICompatibleEmbedding(BaseEmbedding):
    """LlamaIndex BaseEmbedding adapter backed by the configured OpenAI-compatible embedder."""

    dimensions: int | None = Field(default=None)
    send_dimensions: bool = Field(default=False)

    def __init__(
        self,
        model_name: str | None = None,
        dimensions: int | None = None,
        send_dimensions: bool | None = None,
        embed_batch_size: int = 32,
        **kwargs: Any,
    ):
        resolved_model = (
            model_name if model_name is not None else settings.EMBEDDING_MODEL_NAME
        )
        resolved_dims = (
            dimensions if dimensions is not None else settings.EMBEDDING_DIMENSIONS
        )
        resolved_send_dims = (
            send_dimensions
            if send_dimensions is not None
            else (True if dimensions is not None else settings.EMBEDDING_SEND_DIMENSIONS)
        )
        super().__init__(
            model_name=resolved_model,
            dimensions=resolved_dims,
            send_dimensions=resolved_send_dims,
            embed_batch_size=embed_batch_size,
            **kwargs,
        )

    async def _embed_texts_async(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        client = create_embedder_client()
        try:
            results: list[list[float]] = []
            batch_size = max(1, int(self.embed_batch_size))
            for idx in range(0, len(texts), batch_size):
                batch = texts[idx : idx + batch_size]
                request_kwargs: dict[str, Any] = {
                    "input": batch,
                    "encoding_format": "float",
                    "model": self.model_name,
                }
                if self.send_dimensions and self.dimensions is not None:
                    request_kwargs["dimensions"] = self.dimensions
                response = await client.embeddings.create(**request_kwargs)
                ordered = [
                    item
                    for _, item in sorted(
                        enumerate(response.data),
                        key=lambda pair: (
                            pair[1].index if pair[1].index is not None else pair[0]
                        ),
                    )
                ]
                results.extend(item.embedding for item in ordered)
            return results
        finally:
            await client.close()

    def _get_query_embedding(self, query: str) -> list[float]:
        return _run_sync(self._aget_query_embedding(query))

    async def _aget_query_embedding(self, query: str) -> list[float]:
        vectors = await self._embed_texts_async([query])
        if not vectors:
            raise ValueError("Returned no vector embeddings for semantic query.")
        return vectors[0]

    def _get_text_embedding(self, text: str) -> list[float]:
        return _run_sync(self._aget_text_embedding(text))

    async def _aget_text_embedding(self, text: str) -> list[float]:
        vectors = await self._embed_texts_async([text])
        if not vectors:
            raise ValueError("Returned no vector embeddings for semantic text.")
        return vectors[0]

    def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        return _run_sync(self._aget_text_embeddings(texts))

    async def _aget_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        return await self._embed_texts_async(texts)


def build_semantic_embedding() -> BaseEmbedding | None:
    """Build the configured semantic chunking embedding adapter from Settings."""
    backend = settings.SEMANTIC_CHUNKING_BACKEND
    if backend == "disabled":
        return None
    if backend == "openai_compatible":
        return OpenAICompatibleEmbedding()
    if backend == "huggingface":
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding

        return HuggingFaceEmbedding(
            model_name=settings.SEMANTIC_CHUNKING_MODEL,
            device=settings.SEMANTIC_CHUNKING_DEVICE,
        )
    raise ValueError(f"Unsupported SEMANTIC_CHUNKING_BACKEND: '{backend}'.")
