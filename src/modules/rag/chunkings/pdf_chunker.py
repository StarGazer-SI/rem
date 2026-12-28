import os
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from loguru import logger
from PIL import Image
from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.datamodel.settings import settings as docling_settings
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.transforms.chunker.tokenizer.base import BaseTokenizer
from docling_core.transforms.chunker.tokenizer.openai import OpenAITokenizer
from docling_core.types.doc.document import DoclingDocument
from docling_core.types.doc.labels import DocItemLabel
from llama_index.core.schema import BaseNode, Document as LIDocument, MetadataMode
from llama_index.node_parser.docling import DoclingNodeParser
from llama_index.readers.docling import DoclingReader
from pydantic import ConfigDict

from core.settings import settings
from modules.rag.chunkings.base import BaseChunker, ImageTask
from modules.rag.chunkings.schema import (
    AssetMetadata,
    ChunkResult,
    DocumentChunk,
    DocumentMetadata,
)
from utils.tokenizer import FallbackTokenizer, get_tokenizer

_TABLE_LABELS = {DocItemLabel.TABLE.value}
_IMAGE_LABELS = {DocItemLabel.PICTURE.value, DocItemLabel.CHART.value}


class _FallbackDoclingTokenizer(BaseTokenizer):
    """Docling BaseTokenizer wrapper around offline FallbackTokenizer."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    tokenizer: FallbackTokenizer
    max_tokens: int

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text=text))

    def get_max_tokens(self) -> int:
        return self.max_tokens

    def get_tokenizer(self) -> FallbackTokenizer:
        return self.tokenizer


class PDFChunker(BaseChunker):
    """Convert and chunk a PDF document into ``list[DocumentChunk]``."""

    def __init__(
        self,
        path: Path | str | None = None,
        do_ocr: bool = False,
        do_tbl_structure: bool = False,
        generate_picture_images: bool = False,
        image_scale: float = 2.0,
        source: str | None = None,
        max_tokens: int = 512,
        merge_peers: bool = True,
        artifacts_path: Path | str | None = None,
        tokenizer_encoding: str | None = None,
    ):
        super().__init__(path=path, source=source)
        self.generate_picture_images = generate_picture_images
        resolved_artifacts = (
            artifacts_path
            if artifacts_path is not None
            else settings.DOCLING_ARTIFACTS_PATH
        )
        pipeline_kwargs: dict[str, Any] = {
            "do_ocr": bool(do_ocr) and settings.DOCLING_OCR_ENABLED,
            "do_table_structure": do_tbl_structure,
            "generate_picture_images": generate_picture_images,
            "images_scale": image_scale,
        }
        if resolved_artifacts and str(resolved_artifacts).strip():
            artifacts_dir = Path(str(resolved_artifacts).strip())
            if artifacts_dir.is_dir() and not any(artifacts_dir.iterdir()):
                logger.warning(
                    "DOCLING_ARTIFACTS_PATH '{}' is empty; omitting artifacts_path so Docling can auto-download models.",
                    artifacts_dir,
                )
                os.environ.pop("DOCLING_ARTIFACTS_PATH", None)
                docling_settings.artifacts_path = None
            else:
                pipeline_kwargs["artifacts_path"] = artifacts_dir
        else:
            # Ensure blank DOCLING_ARTIFACTS_PATH="" in container env cannot make Docling resolve Path(".")
            if not (os.environ.get("DOCLING_ARTIFACTS_PATH") or "").strip():
                os.environ.pop("DOCLING_ARTIFACTS_PATH", None)
            if docling_settings.artifacts_path is not None and str(docling_settings.artifacts_path) in ("", "."):
                docling_settings.artifacts_path = None
        opts = PdfPipelineOptions(**pipeline_kwargs)
        self.converter = DocumentConverter(
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
        )
        raw_tokenizer = get_tokenizer(tokenizer_encoding)
        if isinstance(raw_tokenizer, FallbackTokenizer):
            tokenizer: BaseTokenizer = _FallbackDoclingTokenizer(
                tokenizer=raw_tokenizer,
                max_tokens=max_tokens,
            )
        else:
            tokenizer = OpenAITokenizer(
                tokenizer=raw_tokenizer,
                max_tokens=max_tokens,
            )
        self.node_parser = DoclingNodeParser(
            chunker=HybridChunker(
                tokenizer=tokenizer,
                merge_peers=merge_peers,
            )
        )


    def chunk(
        self,
        document_id: UUID,
        path: Path | str | None = None,
        source: str | None = None,
        content_hash: str | None = None,
    ) -> list[DocumentChunk]:
        return self.chunk_with_assets(
            document_id=document_id,
            path=path,
            source=source,
            content_hash=content_hash,
        ).chunks


    def chunk_with_assets(
        self,
        document_id: UUID,
        path: Path | str | None = None,
        source: str | None = None,
        content_hash: str | None = None,
    ) -> ChunkResult:
        target_path = (
            path
            if path is not None
            else self.path
        )
        if target_path is None:
            raise ValueError("Provide a file path.")

        reader = DoclingReader(
            doc_converter=self.converter,
            export_type=DoclingReader.ExportType.JSON,
        )

        docs = reader.load_data(target_path)
        nodes = self.node_parser.get_nodes_from_documents(docs)

        resolved_source = source if source is not None else (
            self.source if path is None and self.source is not None else str(target_path)
        )
        doc_source = resolved_source[:500]
        chunks: list[DocumentChunk] = []
        asset_counter = 0
        for node in nodes:
            chunk, asset_counter = self._node_to_chunk(
                document_id=document_id,
                node=node,
                source=doc_source,
                asset_counter=asset_counter,
                content_hash=content_hash,
            )
            chunks.append(chunk)

        image_pairs: list[tuple[DocumentChunk, Image.Image]] = []
        if self.generate_picture_images:
            image_tasks, asset_counter = self._extract_image_tasks(
                document_id=document_id,
                docs=docs,
                source=doc_source,
                asset_counter=asset_counter,
                content_hash=content_hash,
            )
            if image_tasks:
                image_pairs = self.run_async(
                    self.describe_image_chunks(image_tasks, image_from_pdf=True)
                )
                chunks.extend(img_chunk for img_chunk, _ in image_pairs)

        return ChunkResult(chunks=chunks, image_assets=image_pairs)


    def _node_to_chunk(
        self,
        document_id: UUID,
        node: BaseNode,
        source: str,
        asset_counter: int,
        content_hash: str | None = None,
    ) -> tuple[DocumentChunk, int]:
        meta = node.metadata or {}
        doc_items: list[dict[str, Any]] = meta.get("doc_items") or []

        chunk_type = self._resolve_chunk_type(doc_items)
        content = node.get_content(metadata_mode=MetadataMode.NONE)
        embed_text = self._build_embed_text(
            chunk_type=chunk_type,
            content=content,
            metadata=meta,
        )

        headings = meta.get("headings")
        hierarchy_path = (
            " > ".join(str(h) for h in headings if h)
            if isinstance(headings, list) and any(headings)
            else None
        )

        doc_metadata = DocumentMetadata(
            source=source,
            page=self._extract_page(doc_items),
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
            ),
        )

        asset_metadata: AssetMetadata | None = None
        if chunk_type in ("table", "image"):
            asset_counter += 1
            preferred_labels = _TABLE_LABELS if chunk_type == "table" else _IMAGE_LABELS
            asset_metadata = AssetMetadata(
                bbox=self._extract_bbox(doc_items, preferred_labels=preferred_labels),
                asset_id=self.build_asset_id(
                    source=source,
                    content_hash=doc_metadata.content_hash,
                    asset_counter=asset_counter,
                ),
                asset_key=None,
            )

        chunk_id = self.to_uuid(node.node_id)
        assert chunk_id is not None

        chunk = DocumentChunk(
            document_id=document_id,
            id=chunk_id,
            type=chunk_type,
            embed_text=embed_text,
            content=content or None,
            metadata=doc_metadata,
            asset_metadata=asset_metadata,
        )
        return chunk, asset_counter


    def _extract_image_tasks(
        self,
        document_id: UUID,
        docs: list[LIDocument],
        source: str,
        asset_counter: int,
        content_hash: str | None = None,
    ) -> tuple[list[ImageTask], int]:
        """Extract meaningful cropped PIL images from Docling JSON docs into ImageTasks."""
        image_tasks: list[ImageTask] = []

        for li_doc in docs:
            dl_doc = DoclingDocument.model_validate_json(li_doc.get_content())
            parent_id = self.to_uuid(li_doc.doc_id)
            doc_hash = content_hash
            if doc_hash is None:
                if dl_doc.origin and dl_doc.origin.binary_hash is not None:
                    doc_hash = str(dl_doc.origin.binary_hash)
                else:
                    doc_hash = li_doc.hash

            for pic in dl_doc.pictures:
                pil_img = pic.get_image(dl_doc)
                if pil_img is None or not self.is_meaningful_image(pil_img):
                    continue

                page: int | None = None
                bbox: list[int] = []
                if pic.prov:
                    prov = pic.prov[0]
                    page = int(prov.page_no)
                    if prov.bbox is not None:
                        bbox = [
                            round(prov.bbox.l),
                            round(prov.bbox.t),
                            round(prov.bbox.r),
                            round(prov.bbox.b),
                        ]

                caption = pic.caption_text(dl_doc).strip() or None
                asset_counter += 1
                img_chunk = DocumentChunk(
                    document_id=document_id,
                    id=uuid4(),
                    type="image",
                    embed_text=caption,
                    content=caption,
                    metadata=DocumentMetadata(
                        source=source,
                        page=page,
                        path=None,
                        parent_id=parent_id,
                        content_hash=doc_hash,
                    ),
                    asset_metadata=AssetMetadata(
                        bbox=bbox,
                        asset_id=self.build_asset_id(
                            source=source,
                            content_hash=doc_hash,
                            asset_counter=asset_counter,
                        ),
                        asset_key=None,
                    ),
                )
                image_tasks.append(
                    ImageTask(
                        chunk=img_chunk,
                        image=pil_img,
                        caption=caption,
                    )
                )

        return image_tasks, asset_counter


    def _resolve_chunk_type(self, doc_items: list[dict[str, Any]]) -> str:
        labels = {item.get("label") for item in doc_items if isinstance(item, dict)}
        if labels & _TABLE_LABELS:
            return "table"
        if labels & _IMAGE_LABELS:
            return "image"
        return "text"


    def _extract_page(self, doc_items: list[dict[str, Any]]) -> int | None:
        for item in doc_items:
            if not isinstance(item, dict):
                continue
            for prov in item.get("prov") or []:
                if isinstance(prov, dict) and prov.get("page_no") is not None:
                    return int(prov["page_no"])
        return None


    def _extract_bbox(
        self,
        doc_items: list[dict[str, Any]],
        preferred_labels: set[str] | None = None,
    ) -> list[int]:
        dict_items = [item for item in doc_items if isinstance(item, dict)]
        if preferred_labels:
            ordered_items = [
                item for item in dict_items if item.get("label") in preferred_labels
            ] + [
                item for item in dict_items if item.get("label") not in preferred_labels
            ]
        else:
            ordered_items = dict_items

        for item in ordered_items:
            for prov in item.get("prov") or []:
                bbox = prov.get("bbox") if isinstance(prov, dict) else None
                if isinstance(bbox, dict) and all(
                    k in bbox for k in ("l", "t", "r", "b")
                ):
                    return [
                        round(bbox["l"]),
                        round(bbox["t"]),
                        round(bbox["r"]),
                        round(bbox["b"]),
                    ]
        return []


    def _build_embed_text(
        self,
        chunk_type: str,
        content: str,
        metadata: dict[str, Any],
    ) -> str | None:
        headings = metadata.get("headings") or []
        captions = metadata.get("captions") or []

        header = " > ".join(str(h) for h in headings if h)
        caption = "\n".join(str(c) for c in captions if c)

        if chunk_type == "image":
            image_caption = caption or content
            parts = [p for p in (header, image_caption) if p]
        elif chunk_type == "table":
            table_caption = caption if caption and caption not in content else ""
            parts = [p for p in (header, table_caption, content) if p]
        else:
            parts = [p for p in (header, content) if p]

        return "\n".join(parts) if parts else None
