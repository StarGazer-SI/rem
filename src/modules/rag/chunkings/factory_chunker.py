from loguru import logger
from pathlib import Path
from uuid import UUID

import pymupdf
from llama_index.core.base.embeddings.base import BaseEmbedding

from core.runtime_config import get_runtime_config
from core.settings import settings
from modules.rag.chunkings.base import BaseChunker
from modules.rag.chunkings.code_chunker import CodeChunker, EXT_TO_LANG
from modules.rag.chunkings.md_chunker import MDChunker
from modules.rag.chunkings.pdf_chunker import PDFChunker
from modules.rag.chunkings.schema import ChunkResult, PDFTriage
from modules.rag.chunkings.semantic_embedding import build_semantic_embedding
from modules.rag.chunkings.tabular_chunker import TabularChunker
from modules.rag.chunkings.txt_chunker import TXTChunker
from modules.rag.ingestions.loader import LoadedFile


MD_EXTENSIONS: frozenset[str] = frozenset({"md", "markdown"})
TXT_EXTENSIONS: frozenset[str] = frozenset({"txt", "text", "log"})
TABULAR_EXTENSIONS: frozenset[str] = frozenset({"xlsx", "xlsm", "csv", "tsv"})
CODE_EXTENSIONS: frozenset[str] = frozenset(ext.lstrip(".") for ext in EXT_TO_LANG)
SUPPORTED_EXTENSIONS: frozenset[str] = (
    frozenset({"pdf"})
    | MD_EXTENSIONS
    | TXT_EXTENSIONS
    | TABULAR_EXTENSIONS
    | CODE_EXTENSIONS
)


class FactoryChunker:
    def __init__(
        self,
        max_tokens: int | None = None,
        merge_peers: bool | None = None,
        semantic_embedding: BaseEmbedding | None = None,
    ):
        c_cfg = get_runtime_config().rag_chunking
        self.max_tokens = max_tokens if max_tokens is not None else c_cfg.pdf_max_tokens
        self.merge_peers = merge_peers if merge_peers is not None else c_cfg.pdf_merge_peers
        self.image_scale = c_cfg.pdf_image_scale
        self._semantic_embedding_override = semantic_embedding

        # Heavy Docling PDFChunker variants and semantic TXTChunker are lazily
        # instantiated on first use and cached for reuse across ingestions.
        self._docling_image_table: PDFChunker | None = None
        self._docling_image_only: PDFChunker | None = None
        self._docling_table_only: PDFChunker | None = None
        self._docling_layout_only: PDFChunker | None = None
        self._txt_chunker: TXTChunker | None = None
        self._tabular_chunker: TabularChunker | None = None

        self.md_chunker = MDChunker()
        self.code_chunker = CodeChunker()

    @property
    def docling_image_table(self) -> PDFChunker:
        if self._docling_image_table is None:
            self._docling_image_table = PDFChunker(
                do_ocr=True,
                do_tbl_structure=True,
                generate_picture_images=True,
                image_scale=self.image_scale,
                max_tokens=self.max_tokens,
                merge_peers=self.merge_peers,
            )
        return self._docling_image_table

    @docling_image_table.setter
    def docling_image_table(self, value: PDFChunker | None) -> None:
        self._docling_image_table = value

    @property
    def docling_image_only(self) -> PDFChunker:
        if self._docling_image_only is None:
            self._docling_image_only = PDFChunker(
                do_ocr=True,
                generate_picture_images=True,
                image_scale=self.image_scale,
                do_tbl_structure=False,
                max_tokens=self.max_tokens,
                merge_peers=self.merge_peers,
            )
        return self._docling_image_only

    @docling_image_only.setter
    def docling_image_only(self, value: PDFChunker | None) -> None:
        self._docling_image_only = value

    @property
    def docling_table_only(self) -> PDFChunker:
        if self._docling_table_only is None:
            self._docling_table_only = PDFChunker(
                do_ocr=False,
                do_tbl_structure=True,
                max_tokens=self.max_tokens,
                merge_peers=self.merge_peers,
            )
        return self._docling_table_only

    @docling_table_only.setter
    def docling_table_only(self, value: PDFChunker | None) -> None:
        self._docling_table_only = value

    @property
    def docling_layout_only(self) -> PDFChunker:
        if self._docling_layout_only is None:
            self._docling_layout_only = PDFChunker(
                do_ocr=False,
                do_tbl_structure=False,
                generate_picture_images=False,
                max_tokens=self.max_tokens,
                merge_peers=self.merge_peers,
            )
        return self._docling_layout_only

    @docling_layout_only.setter
    def docling_layout_only(self, value: PDFChunker | None) -> None:
        self._docling_layout_only = value

    @property
    def txt_chunker(self) -> TXTChunker:
        if self._txt_chunker is None:
            semantic_embedder = (
                self._semantic_embedding_override
                if self._semantic_embedding_override is not None
                else build_semantic_embedding()
            )
            self._txt_chunker = TXTChunker(semantic_chunker=semantic_embedder)
        return self._txt_chunker

    @txt_chunker.setter
    def txt_chunker(self, value: TXTChunker | None) -> None:
        self._txt_chunker = value

    @property
    def tabular_chunker(self) -> TabularChunker:
        if self._tabular_chunker is None:
            duckdb_path = settings.DUCKDB_NAME if settings.ENABLE_DUCKDB else None
            self._tabular_chunker = TabularChunker(
                max_tokens=self.max_tokens,
                table_format="markdown",
                duckdb_path=duckdb_path,
                extract_images=True,
            )
        return self._tabular_chunker

    @tabular_chunker.setter
    def tabular_chunker(self, value: TabularChunker | None) -> None:
        self._tabular_chunker = value

    def detect_file_type(self, file: Path | str) -> str:
        """Detect file type from extension."""
        file_path = Path(file)
        suffix = file_path.suffix.lower().lstrip(".")
        return suffix if suffix else "unknown"

    def pdf_triage(self, file: Path | str) -> PDFTriage:
        """Identify tables or images in a PDF to route to the right chunker."""
        if self.detect_file_type(file) != "pdf":
            logger.error("pdf_triage expected a PDF file, got: %s", file)
            raise ValueError(f"Expected a PDF file, got: {file}")

        has_image = False
        has_table = False

        with pymupdf.open(file) as doc:
            for page in doc:
                text = page.get_text("text").strip()
                page_has_images = bool(page.get_images(full=True))
                page_has_tables = len(page.find_tables().tables) > 0

                if page_has_images or len(text) < 50:
                    has_image = True
                if page_has_tables:
                    has_table = True

                if has_image and has_table:
                    logger.info("PDF triage [%s] -> DOCLING_IMAGE_TABLE", file)
                    return PDFTriage.DOCLING_IMAGE_TABLE

        if has_image:
            logger.info("PDF triage [%s] -> DOCLING_IMAGE_ONLY", file)
            return PDFTriage.DOCLING_IMAGE_ONLY
        if has_table:
            logger.info("PDF triage [%s] -> DOCLING_TABLE_ONLY", file)
            return PDFTriage.DOCLING_TABLE_ONLY

        logger.info("PDF triage [%s] -> FAST_CHUNKING", file)
        return PDFTriage.FAST_CHUNKING

    def is_multi_column_pdf(self, file: Path | str) -> bool:
        """Detect side-by-side body text columns so multi-column PDFs use Docling layout parsing."""
        with pymupdf.open(file) as doc:
            for page in doc:
                page_w = page.rect.width
                page_h = page.rect.height
                if page_w <= 0 or page_h <= 0:
                    continue

                narrow_body_blocks: list[tuple[float, float, float, float]] = []
                for x0, y0, x1, y1, text, _block_no, block_type in page.get_text("blocks"):
                    if block_type != 0:
                        continue
                    cleaned = text.strip()
                    if len(cleaned) < 40:
                        continue
                    # Ignore top/bottom header & footer bands
                    y_mid = (y0 + y1) / 2.0
                    if y_mid < page_h * 0.08 or y_mid > page_h * 0.92:
                        continue
                    # Only consider column-width blocks (not full-width single-column paragraphs)
                    if (x1 - x0) > page_w * 0.58:
                        continue
                    narrow_body_blocks.append((x0, y0, x1, y1))

                # Check if any two narrow body blocks sit side-by-side (horizontally separated, vertically overlapping)
                for i in range(len(narrow_body_blocks)):
                    ax0, ay0, ax1, ay1 = narrow_body_blocks[i]
                    for j in range(i + 1, len(narrow_body_blocks)):
                        bx0, by0, bx1, by1 = narrow_body_blocks[j]
                        x_gap = max(bx0 - ax1, ax0 - bx1)
                        y_overlap = min(ay1, by1) - max(ay0, by0)
                        if x_gap >= 8.0 and y_overlap >= 10.0:
                            logger.info("Detected multi-column layout in PDF: %s", file)
                            return True
        return False

    def factory_chunker(
        self,
        document_id: UUID,
        loaded: LoadedFile,
    ) -> ChunkResult:
        """Load file(s) from URL or local path/dir, check file type, triage, and chunk."""
        file_type = self.detect_file_type(loaded.local_path)
        logger.info("Detected file_type='%s' for: %s", file_type, loaded.source)

        if file_type == "pdf":
            triage = self.pdf_triage(loaded.local_path)

            if triage == PDFTriage.DOCLING_IMAGE_TABLE:
                logger.info("Routing '%s' -> docling_image_table", loaded.source)
                selected: BaseChunker = self.docling_image_table
            elif triage == PDFTriage.DOCLING_IMAGE_ONLY:
                logger.info("Routing '%s' -> docling_image_only", loaded.source)
                selected = self.docling_image_only
            elif triage == PDFTriage.DOCLING_TABLE_ONLY:
                logger.info("Routing '%s' -> docling_table_only", loaded.source)
                selected = self.docling_table_only
            else:
                if self.is_multi_column_pdf(loaded.local_path):
                    # Multi-column text PDF: use Docling layout parser to preserve column reading order & hierarchy
                    logger.info("Routing '%s' -> docling_layout_only (multi-column PDF)", loaded.source)
                    selected = self.docling_layout_only
                else:
                    # simple 1-column PDF (no image/table): convert PDF -> MD via MDChunker
                    logger.info("Routing '%s' -> md_chunker (fast PDF -> MD)", loaded.source)
                    selected = self.md_chunker
        elif file_type in MD_EXTENSIONS:
            logger.info("Routing '%s' -> md_chunker", loaded.source)
            selected = self.md_chunker
        elif file_type in TXT_EXTENSIONS:
            logger.info("Routing '%s' -> txt_chunker", loaded.source)
            selected = self.txt_chunker
        elif file_type in CODE_EXTENSIONS:
            logger.info("Routing '%s' -> code_chunker", loaded.source)
            selected = self.code_chunker
        elif file_type in TABULAR_EXTENSIONS:
            logger.info("Routing '%s' -> tabular_chunker", loaded.source)
            selected = self.tabular_chunker
        else:
            logger.warning("Unsupported file type '%s': %s", file_type, loaded.source)
            raise ValueError(f"Unsupported file type '{file_type}': {loaded.source}")

        result = selected.chunk_with_assets(
            document_id=document_id,
            path=loaded.local_path,
            source=loaded.source,
            content_hash=loaded.content_hash,
        )
        logger.info(
            "Produced %d chunk(s), %d image(s), and %d tabular table(s) for: %s",
            len(result.chunks),
            len(result.image_assets),
            len(result.tabular_tables),
            loaded.source,
        )
        return result
