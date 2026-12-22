from pathlib import Path
from typing import Any
from uuid import UUID

from llama_index.core import Document
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import MarkdownNodeParser, SentenceSplitter
from llama_index.core.node_parser.text.sentence import CHUNKING_REGEX
from llama_index.core.node_parser.text.utils import split_by_regex
from llama_index.core.schema import BaseNode, MetadataMode
from liteparse.parser import LiteParse

from modules.rag.chunkings.base import BaseChunker
from core.runtime_config import get_runtime_config
from modules.rag.chunkings.schema import DocumentChunk, DocumentMetadata
from utils.tokenizer import get_tokenizer


class MDChunker(BaseChunker):
    def __init__(
        self,
        path: Path | str | None = None,
        source: str | None = None,
        tokenizer_encoding: str | None = None,
    ):
        super().__init__(path=path, source=source)
        self.parser = LiteParse(
            output_format="markdown",
            image_mode="off",
            ocr_enabled=False,
        )
        self._tokenizer_encoding = tokenizer_encoding
        self._tokenizer: Any | None = None

    @property
    def tokenizer(self) -> Any:
        if self._tokenizer is None:
            self._tokenizer = get_tokenizer(self._tokenizer_encoding)
        return self._tokenizer

    def chunk(
        self,
        document_id: UUID,
        path: Path | str | None = None,
        source: str | None = None,
        content_hash: str | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> list[DocumentChunk]:
        c_cfg = get_runtime_config().rag_chunking
        chunk_size = chunk_size if chunk_size is not None else c_cfg.md_chunk_size
        chunk_overlap = (
            chunk_overlap if chunk_overlap is not None else c_cfg.md_chunk_overlap
        )
        target_path = path if path is not None else self.path
        if target_path is None:
            raise ValueError("Provide a file path.")

        resolved_source = source if source is not None else (
            self.source if path is None and self.source is not None else str(target_path)
        )
        doc_source = resolved_source[:500]

        file_path = Path(target_path)
        if file_path.suffix.lower() in (".md", ".markdown"):
            text = file_path.read_text(encoding="utf-8")
            total_pages = 1
        else:
            result = self.parser.parse(str(target_path))
            text = result.text
            total_pages = result.total_pages

        doc = Document(
            text=text,
            metadata={
                "source": doc_source,
                "total_pages": total_pages,
            },
        )
        nodes = self._pipeline(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        ).run(documents=[doc])

        chunks: list[DocumentChunk] = []
        for node in nodes:
            chunk = self._node_to_chunk(
                document_id=document_id,
                node=node,
                source=doc_source,
                content_hash=content_hash,
            )
            chunks.append(chunk)

        # properly link metadata prev/next node to correct node
        # so the first prev node[0] will equal to None,
        # and the first next node[0] will equal to the next node
        # None  <--  [ A ]  <-->  [ B ]  <-->  [ C ]  -->  None
        for i, chunk in enumerate(chunks):
            chunk.metadata.prev_id = chunks[i - 1].id if i > 0 else None
            chunk.metadata.next_id = chunks[i + 1].id if i < len(chunks) - 1 else None

        return chunks


    def _node_to_chunk(
        self,
        document_id: UUID,
        node: BaseNode,
        source: str,
        content_hash: str | None = None,
    ) -> DocumentChunk:
        meta = node.metadata or {}
        content = node.get_content(metadata_mode=MetadataMode.NONE)
        hierarchy_path = self._extract_header_path(meta)
        embed_text = self._build_embed_text(
            content=content,
            header=hierarchy_path,
        )
        
        doc_metadata = DocumentMetadata(
            source=source,
            page=1, # md has 1 page only
            path=hierarchy_path,
            parent_id=self.to_uuid(
                node.source_node.node_id if node.source_node else None
            ),
            prev_id=self.to_uuid(
                node.prev_node.node_id if node.prev_node else None
            ),
            next_id=self.to_uuid(
                node.next_node.node_id if node.next_node else None
            ),
            content_hash=self.extract_content_hash(
                node=node,
                metadata=meta,
                content=content,
                content_hash=content_hash,
            )
        )
        
        chunk_id = self.to_uuid(node.node_id)
        assert chunk_id is not None

        chunk = DocumentChunk(
            document_id=document_id,
            id=chunk_id,
            type="text",
            embed_text=embed_text,
            content=content or None,
            metadata=doc_metadata,
            asset_metadata=None, # md file doesn't have assets
        )
        return chunk


    def _pipeline(
        self,
        chunk_size: int = 450,
        chunk_overlap: int = 50,
    ) -> IngestionPipeline:
        return IngestionPipeline(
            transformations=[
                MarkdownNodeParser(),
                SentenceSplitter(
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    tokenizer=self.tokenizer.encode,
                    chunking_tokenizer_fn=split_by_regex(CHUNKING_REGEX),
                )
            ]
        )


    def _extract_header_path(self, metadata: dict[str, Any]) -> str | None:
        header_path = metadata.get("header_path")
        if isinstance(header_path, str):
            parts = [h.strip() for h in header_path.split("/") if h.strip()]
            return " > ".join(parts) if parts else None
        return None

    def _build_embed_text(
        self,
        content: str,
        header: str | None = None,
    ) -> str | None:
        parts = [p for p in (header, content) if p]
        return "\n".join(parts) if parts else None
    