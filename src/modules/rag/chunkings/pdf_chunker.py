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
                existing_chunks=chunks,
            )
            if image_tasks:
                image_pairs = self.run_async(
                    self.describe_image_chunks(image_tasks, image_from_pdf=True)
                )
                # Remove duplicate un-transcribed placeholder image chunks emitted by HybridChunker
                # so the VLM-transcribed chunks (with S3 asset_key & full text) are never displaced.
                chunks = self._merge_described_image_chunks(
                    base_chunks=chunks,
                    described_image_chunks=[img_chunk for img_chunk, _ in image_pairs],
                )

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
        existing_chunks: list[DocumentChunk] | None = None,
    ) -> tuple[list[ImageTask], int]:
        """Extract meaningful cropped PIL images from Docling JSON docs into ImageTasks.

        Enriches each extracted picture chunk with surrounding section heading path,
        page-level context hint, and neighbor links from ``existing_chunks`` so retrieval,
        manifests, and ``expand_chunk_context`` seamlessly reach image transcriptions.
        """
        image_tasks: list[ImageTask] = []
        base_chunks = list(existing_chunks or [])

        # Index nearest heading/text context per page from parsed text/table chunks
        page_paths: dict[int, str] = {}
        page_snippets: dict[int, str] = {}
        placeholder_by_page: dict[int, list[DocumentChunk]] = {}
        for ch in base_chunks:
            pg = ch.metadata.page
            if ch.type == "image":
                if pg is not None:
                    placeholder_by_page.setdefault(pg, []).append(ch)
                continue
            if pg is not None:
                if ch.metadata.path and pg not in page_paths:
                    page_paths[pg] = ch.metadata.path
                snippet = (ch.content or "").strip()
                if snippet and pg not in page_snippets:
                    page_snippets[pg] = snippet[:300]

        consumed_placeholders: set[UUID] = set()
        page_fig_counter: dict[int | None, int] = {}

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
                page_fig_counter[page] = page_fig_counter.get(page, 0) + 1
                fig_num = page_fig_counter[page]

                matched_placeholder = self._match_placeholder_image_chunk(
                    page=page,
                    bbox=bbox,
                    placeholders=placeholder_by_page.get(page, []) if page is not None else [],
                    consumed=consumed_placeholders,
                )

                inherited_path: str | None = None
                prev_id: UUID | None = None
                next_id: UUID | None = None
                chunk_id = uuid4()
                if matched_placeholder is not None:
                    consumed_placeholders.add(matched_placeholder.id)
                    chunk_id = matched_placeholder.id
                    inherited_path = matched_placeholder.metadata.path
                    prev_id = matched_placeholder.metadata.prev_id
                    next_id = matched_placeholder.metadata.next_id
                    if not caption and matched_placeholder.content:
                        caption = matched_placeholder.content.strip() or None

                if not inherited_path:
                    page_heading = page_paths.get(page) if page is not None else None
                    if page_heading:
                        inherited_path = f"{page_heading} > Figure {fig_num}"
                    elif page is not None:
                        inherited_path = f"Page {page} > Figure {fig_num}"
                    else:
                        inherited_path = f"Figure {fig_num}"

                context_parts = [f"Section: {inherited_path}"]
                if page is not None:
                    context_parts.append(f"Page: {page}")
                    if page in page_snippets:
                        context_parts.append(f"Surrounding page text: {page_snippets[page]}")
                context_hint = "\n".join(context_parts)

                asset_counter += 1
                img_chunk = DocumentChunk(
                    document_id=document_id,
                    id=chunk_id,
                    type="image",
                    embed_text="\n".join(p for p in (inherited_path, caption) if p) or None,
                    content=caption,
                    metadata=DocumentMetadata(
                        source=source,
                        page=page,
                        path=inherited_path,
                        parent_id=parent_id,
                        prev_id=prev_id,
                        next_id=next_id,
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
                        context_hint=context_hint,
                    )
                )

        return image_tasks, asset_counter

    @staticmethod
    def _match_placeholder_image_chunk(
        *,
        page: int | None,
        bbox: list[int],
        placeholders: list[DocumentChunk],
        consumed: set[UUID],
    ) -> DocumentChunk | None:
        """Match an extracted Docling picture to its HybridChunker placeholder chunk on the same page."""
        available = [ch for ch in placeholders if ch.id not in consumed]
        if not available:
            return None
        if len(bbox) == 4:
            best: DocumentChunk | None = None
            best_dist: float | None = None
            for ch in available:
                ch_bbox = ch.asset_metadata.bbox if ch.asset_metadata else []
                if len(ch_bbox) == 4:
                    dist = sum(abs(a - b) for a, b in zip(bbox, ch_bbox))
                    if best_dist is None or dist < best_dist:
                        best_dist = dist
                        best = ch
            if best is not None and (best_dist is None or best_dist <= 40):
                return best
        return available[0]

    @staticmethod
    def _merge_described_image_chunks(
        *,
        base_chunks: list[DocumentChunk],
        described_image_chunks: list[DocumentChunk],
    ) -> list[DocumentChunk]:
        """Replace HybridChunker placeholder image chunks with VLM-transcribed chunks and link neighbors."""
        if not described_image_chunks:
            return base_chunks

        described_by_id = {ch.id: ch for ch in described_image_chunks}
        described_pages = {ch.metadata.page for ch in described_image_chunks if ch.metadata.page is not None}
        merged: list[DocumentChunk] = []
        placed_ids: set[UUID] = set()

        for ch in base_chunks:
            if ch.id in described_by_id:
                merged.append(described_by_id[ch.id])
                placed_ids.add(ch.id)
                continue
            # Drop un-transcribed HybridChunker image placeholders on pages where we extracted VLM images
            if (
                ch.type == "image"
                and (ch.asset_metadata is None or not ch.asset_metadata.asset_key)
                and (ch.metadata.page in described_pages or not (ch.content or "").strip())
            ):
                continue
            merged.append(ch)

        # Append any remaining described image chunks and link them to nearest same-page text chunk
        last_chunk_by_page: dict[int, DocumentChunk] = {}
        for ch in merged:
            if ch.metadata.page is not None and ch.type != "image":
                last_chunk_by_page[ch.metadata.page] = ch

        for img_ch in described_image_chunks:
            if img_ch.id in placed_ids:
                continue
            pg = img_ch.metadata.page
            if img_ch.metadata.prev_id is None and pg is not None and pg in last_chunk_by_page:
                neighbor = last_chunk_by_page[pg]
                img_ch.metadata.prev_id = neighbor.id
                if neighbor.metadata.next_id is None:
                    neighbor.metadata.next_id = img_ch.id
            merged.append(img_ch)

        return merged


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
