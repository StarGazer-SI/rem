import asyncio
import base64
import hashlib
from loguru import logger
import re
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse
from uuid import NAMESPACE_URL, UUID, uuid5

from llama_index.core.schema import BaseNode
from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    InternalServerError,
    RateLimitError,
)
from PIL import Image

from modules.rag.chunkings.schema import ChunkResult, DocumentChunk
from clients.openai_client import create_llm_client
from core.runtime_config import get_runtime_config
from core.settings import settings

MODEL_CLIENT_ERROR = (
    RateLimitError,
    InternalServerError,
    APITimeoutError,
    APIConnectionError,
)


@dataclass
class ImageTask:
    """Format-agnostic payload pairing an image chunk with its PIL image and VLM context."""

    chunk: DocumentChunk
    image: Image.Image
    caption: str | None = None
    context_hint: str | None = None


class BaseChunker(ABC):
    """Base contract for document chunkers returning ``list[DocumentChunk]``."""

    def __init__(
        self,
        path: Path | str | None = None,
        source: str | None = None,
    ):
        self.path: Path | str | None = (
            path
            if path is None
            or (isinstance(path, str) and path.startswith(("http://", "https://")))
            else Path(path)
        )
        self.source: str | None = (
            source
            if source is not None
            else (str(self.path) if self.path is not None else None)
        )

    @abstractmethod
    def chunk(
        self,
        document_id: UUID,
        path: Path | str | None = None,
        source: str | None = None,
        content_hash: str | None = None,
    ) -> list[DocumentChunk]:
        """Chunk the document into ``list[DocumentChunk]``."""


    def chunk_with_assets(
        self,
        document_id: UUID,
        path: Path | str | None = None,
        source: str | None = None,
        content_hash: str | None = None,
    ) -> ChunkResult:
        """Chunk the document and return a ``ChunkResult`` (chunks, image_assets, tabular_tables).

        Text-only chunkers inherit this default returning empty asset lists;
        multimodal/tabular chunkers (PDF, Tabular) override it to include extracted
        images and DuckDB table metadata alongside all chunks.
        """
        return ChunkResult(
            chunks=self.chunk(
                document_id=document_id,
                path=path,
                source=source,
                content_hash=content_hash,
            )
        )


    def to_uuid(self, raw_id: str | None) -> UUID | None:
        if raw_id is None:
            return None
        try:
            return UUID(raw_id)
        except ValueError:
            return uuid5(NAMESPACE_URL, raw_id)

    def extract_content_hash(
        self,
        node: BaseNode,
        metadata: dict[str, Any],
        content: str,
        content_hash: str | None = None,
    ) -> str:
        """Return file-level content_hash if provided, otherwise fall back to doc/content hash."""
        if content_hash is not None:
            return content_hash
        origin = metadata.get("origin")
        if isinstance(origin, dict) and origin.get("binary_hash") is not None:
            return str(origin["binary_hash"])
        if node.source_node is not None and node.source_node.hash:
            return node.source_node.hash
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    def extract_source_stem(self, source: str) -> str:
        raw_path = (
            unquote(urlparse(source).path)
            if source.startswith(("http://", "https://"))
            else source
        )
        filename = raw_path.replace("\\", "/").rsplit("/", 1)[-1]
        return Path(filename).stem if filename else ""

    def build_asset_id(
        self,
        source: str,
        content_hash: str | None,
        asset_counter: int,
    ) -> str:
        """Build a bucket-safe asset ID: ``{slug}_{short_hash}_{counter:03d}``."""
        stem = self.extract_source_stem(source)
        slug = re.sub(r"[^a-z0-9]+", "-", stem.lower()).strip("-")[:40] or "doc"
        short_hash = re.sub(r"[^a-z0-9]", "", (content_hash or "").lower())[:12]
        if short_hash:
            return f"{slug}_{short_hash}_{asset_counter:03d}"
        return f"{slug}_{asset_counter:03d}"

    def is_meaningful_image(
        self,
        img: Image.Image,
        min_px: int = 100,
        max_ratio: float = 10.0,
    ) -> bool:
        w, h = img.size
        if w < min_px or h < min_px:
            return False
        return max(w / h, h / w) <= max_ratio

    def encode_png_b64(self, img: Image.Image) -> str:
        buf = BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def run_async(self, coro: Any) -> Any:
        """Run an async coroutine safely from both normal scripts and Jupyter notebooks."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro)

        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result()

    async def describe_image_chunks(
        self,
        image_tasks: list[ImageTask],
        vlm_client: AsyncOpenAI | None = None,
        vlm_name: str | None = None,
        image_from_pdf: bool = False,
        max_concurrency: int = 5,
    ) -> list[tuple[DocumentChunk, Image.Image]]:
        """Pass extracted images + surrounding context to the unified multimodal LLM to generate search descriptions."""
        resolved_vlm_name = (
            vlm_name
            if vlm_name is not None
            else get_runtime_config().models_active.main_llm_model
        )
        sem = asyncio.Semaphore(max_concurrency)
        owns_client = vlm_client is None
        client = create_llm_client() if owns_client else vlm_client

        async def _enrich(task: ImageTask) -> tuple[DocumentChunk, Image.Image] | None:
            chunk = task.chunk
            img = task.image
            if not self.is_meaningful_image(img):
                return None

            b64 = self.encode_png_b64(img)
            caption = (
                task.caption.strip()
                if task.caption and task.caption.strip()
                else (chunk.content.strip() if chunk.content and chunk.content.strip() else None)
            )
            context_hint = (
                task.context_hint.strip()
                if task.context_hint and task.context_hint.strip()
                else f"Section: {chunk.metadata.path or 'No section belong.'}"
            )
            if caption:
                context_hint += f"\nCaption: {caption}"
                
            image_prompt = (
                            f"{context_hint}\n\n"
                            "Write a retrieval description of this figure; it will be embedded for semantic search. "
                            "Transcribe the visible title, axis/column labels, legend entries, entities, and key values with units exactly as shown, and end with the main takeaway. "
                            "Use 3-5 sentences of plain text, dense with specific keywords. "
                            "Describe only what is visible: never guess or invent text, numbers or content, and skip anything unreadable. "
                            "Output only the description: no preamble, no closing remarks, no markdown, no bullets, and never begin with 'This figure/image/chart shows'. "
                            "Bad: 'This figure is a system architecture flowchart describing a ...'"
                            "Good: 'Schema-Aware Chunking pipeline for processing unstructured...'"
                        ) if image_from_pdf else (
                            f"{context_hint}\n\n"
                            "Write a retrieval description of this figure; it will be embedded for semantic search. "
                            "Transcribe the visible title, axis/column labels, legend entries, entities, and key values with units exactly as shown, and end with the main takeaway. "
                            "Use 3-5 sentences of plain text, dense with specific keywords. "
                            "Describe only what is visible: never guess or invent text or numbers, and skip anything unreadable. "
                            "Output only the description: no preamble, no closing remarks, no markdown, no bullets, and never begin with 'This figure/image/chart shows'. "
                            "Bad: 'This figure is a chart that statistically the distribution...' "
                            "Good: 'The statistical distribution of funds...'"
                        )

            async with sem:
                try:
                    vlm_res = await client.chat.completions.create(
                        model=resolved_vlm_name,
                        temperature=0.0,
                        messages=[
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "text",
                                        "text": image_prompt,
                                    },
                                    {
                                        "type": "image_url",
                                        "image_url": {"url": f"data:image/png;base64,{b64}"},
                                    },
                                ],
                            }
                        ],
                    )

                    raw_content = vlm_res.choices[0].message.content
                    description = (raw_content or "").strip() or caption
                    if description:
                        chunk.content = description
                        parts = [
                            p
                            for p in (
                                chunk.metadata.path,
                                caption if caption and caption != description else None,
                                description,
                            )
                            if p
                        ]
                        chunk.embed_text = "\n".join(parts)
                    return chunk, img
                except MODEL_CLIENT_ERROR as exc:
                    logger.error(
                        "LLM provider error. Either rate limit, malformed api or server error. Check: {}: {}",
                        type(exc).__name__,
                        exc,
                    )
                    raise

        try:
            res = await asyncio.gather(*(_enrich(task) for task in image_tasks))
        finally:
            if owns_client:
                await client.close()

        return [r for r in res if r is not None]
