import base64
import hashlib
import io
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import httpx
import openpyxl
import pymupdf
import pytest
from docling.datamodel.base_models import InputFormat
from openai import APIConnectionError, RateLimitError
from openpyxl.drawing.image import Image as XLImage
from PIL import Image, ImageDraw

from modules.rag.chunkings.code_chunker import CodeChunker
from modules.rag.chunkings.factory_chunker import FactoryChunker
from modules.rag.chunkings.md_chunker import MDChunker
from modules.rag.chunkings.pdf_chunker import PDFChunker
from modules.rag.chunkings.schema import ChunkResult, DocumentChunk, PDFTriage, TabularTableMeta
from modules.rag.chunkings.tabular_chunker import TabularChunker
from modules.rag.chunkings.txt_chunker import TXTChunker
from modules.rag.ingestions.loader import FileLoader, LoadedFile

BUCKET_SAFE_ASSET_ID_RE = re.compile(r"^[a-z0-9-]+_[a-f0-9]{12}_\d{3}$")


# ---------------------------------------------------------------------------
# Helpers & Synthetic Document Builders
# ---------------------------------------------------------------------------


def make_png_bytes(width: int = 320, height: int = 240) -> bytes:
    """Create a high-contrast chart-like PNG image so Docling reliably detects it as a picture."""
    img = Image.new("RGB", (width, height), color=(250, 250, 255))
    draw = ImageDraw.Draw(img)

    if width >= 100 and height >= 100:
        # Outer frame and colored bar chart shapes for clear visual contrast
        draw.rectangle([8, 8, width - 9, height - 9], outline=(30, 50, 90), width=3)
        bar_colors = [(40, 110, 200), (220, 90, 60), (50, 160, 100), (160, 80, 180)]
        bar_heights = [0.45, 0.72, 0.60, 0.85]
        bar_w = (width - 80) // len(bar_colors)
        baseline = height - 30
        for idx, (color, ratio) in enumerate(zip(bar_colors, bar_heights)):
            x0 = 40 + idx * bar_w + 8
            x1 = x0 + bar_w - 16
            y0 = int(baseline - (height - 70) * ratio)
            draw.rectangle([x0, y0, x1, baseline], fill=color, outline=(20, 20, 20), width=2)
        draw.line([(30, baseline), (width - 30, baseline)], fill=(20, 20, 20), width=2)
        draw.line([(30, 25), (30, baseline)], fill=(20, 20, 20), width=2)
    else:
        draw.rectangle([0, 0, width - 1, height - 1], fill=(100, 140, 200))

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _draw_table(page: pymupdf.Page, x0: float = 72, y0: float = 100) -> None:
    """Draw a clean 4x3 ruled grid table recognizable by both PyMuPDF and Docling."""
    rows = [
        ["Model", "Latency", "Accuracy"],
        ["Alpha-v1", "120 ms", "91.4%"],
        ["Beta-v2", "95 ms", "94.8%"],
        ["Gamma-v3", "82 ms", "96.2%"],
    ]
    cw, ch = 150.0, 28.0
    shape = page.new_shape()
    for r in range(len(rows) + 1):
        shape.draw_line((x0, y0 + r * ch), (x0 + 3 * cw, y0 + r * ch))
    for c in range(4):
        shape.draw_line((x0 + c * cw, y0), (x0 + c * cw, y0 + len(rows) * ch))
    shape.finish(color=(0, 0, 0), width=1.0)
    shape.commit()

    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            page.insert_text((x0 + c * cw + 10, y0 + r * ch + 18), val, fontsize=11)


def make_text_only_pdf(path: Path, body: str | None = None) -> Path:
    """Create a text-only PDF (>= 50 chars, no tables, no images) -> FAST_CHUNKING."""
    text = body or (
        "Hybrid Retrieval Architecture\n\n"
        "This document describes the ingestion and chunking pipeline used for retrieval. "
        "Simple text-only PDF documents bypass heavy layout models and route directly "
        "through LiteParse into MarkdownNodeParser for fast, structured text chunking."
    )
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_textbox(pymupdf.Rect(72, 72, 520, 720), text, fontsize=11)
    doc.save(path)
    doc.close()
    return path


def make_table_only_pdf(path: Path) -> Path:
    """Create a PDF with intro text (>= 50 chars) and a ruled table -> DOCLING_TABLE_ONLY."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text(
        (72, 65),
        "Quarterly Benchmark Summary comparing model latency and retrieval accuracy across versions.",
        fontsize=11,
    )
    _draw_table(page, x0=72, y0=100)
    doc.save(path)
    doc.close()
    return path


def make_image_only_pdf(path: Path, width: int = 320, height: int = 240) -> Path:
    """Create a PDF with intro text (>= 50 chars) and an embedded PNG -> DOCLING_IMAGE_ONLY."""
    img_bytes = make_png_bytes(width=width, height=height)
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text(
        (72, 65),
        "System Performance Overview illustrating throughput metrics across ingestion stages.",
        fontsize=11,
    )
    rect_w = min(width, 360)
    rect_h = min(height, 260)
    page.insert_image(pymupdf.Rect(72, 110, 72 + rect_w, 110 + rect_h), stream=img_bytes)
    doc.save(path)
    doc.close()
    return path


def make_image_and_table_pdf(path: Path) -> Path:
    """Create a PDF with both a ruled table and an embedded PNG -> DOCLING_IMAGE_TABLE."""
    img_bytes = make_png_bytes(width=320, height=240)
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text(
        (72, 60),
        "Combined Evaluation Report presenting benchmark table figures and visual chart analysis.",
        fontsize=11,
    )
    _draw_table(page, x0=72, y0=95)
    page.insert_image(pymupdf.Rect(72, 260, 392, 500), stream=img_bytes)
    doc.save(path)
    doc.close()
    return path


def make_multipage_table_and_image_pdf(path: Path) -> Path:
    """Page 1 has a table only; Page 2 has an image only -> DOCLING_IMAGE_TABLE."""
    img_bytes = make_png_bytes(width=320, height=240)
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text(
        (72, 60),
        "Page One contains structured tabular benchmark data covering system latency and accuracy.",
        fontsize=11,
    )
    _draw_table(p1, x0=72, y0=95)

    p2 = doc.new_page()
    p2.insert_text(
        (72, 60),
        "Page Two contains an embedded visual diagram summarizing quarterly retrieval throughput.",
        fontsize=11,
    )
    p2.insert_image(pymupdf.Rect(72, 110, 392, 350), stream=img_bytes)
    doc.save(path)
    doc.close()
    return path


def make_sparse_text_pdf(path: Path, text: str = "Scan") -> Path:
    """Create a PDF with < 50 chars of text and no embedded images -> DOCLING_IMAGE_ONLY."""
    doc = pymupdf.open()
    page = doc.new_page()
    if text:
        page.insert_text((72, 72), text, fontsize=11)
    doc.save(path)
    doc.close()
    return path


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assert_doubly_linked(chunks: list[DocumentChunk]) -> None:
    """Verify prev_id / next_id form a valid doubly-linked chain across chunks."""
    if not chunks:
        return
    assert chunks[0].metadata.prev_id is None
    assert chunks[-1].metadata.next_id is None
    for idx in range(len(chunks) - 1):
        assert chunks[idx].metadata.next_id == chunks[idx + 1].id
        assert chunks[idx + 1].metadata.prev_id == chunks[idx].id


class FakeAsyncOpenAI:
    """Drop-in async stub for OpenAI/OpenRouter VLM calls so tests need zero API secrets."""

    instances: list["FakeAsyncOpenAI"] = []
    default_description: str = (
        "Bar chart comparing four retrieval pipeline metrics across categories. "
        "Bars show progressive gains from category one through category four. "
        "Main takeaway: performance improves consistently across stages."
    )
    next_side_effect: Exception | None = None

    def __init__(self, *args, **kwargs):
        self.init_args = args
        self.init_kwargs = kwargs
        self.calls: list[dict] = []
        self.close = AsyncMock(return_value=None)
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=AsyncMock(side_effect=self._create))
        )
        FakeAsyncOpenAI.instances.append(self)

    async def _create(self, **kwargs):
        self.calls.append(kwargs)
        if FakeAsyncOpenAI.next_side_effect is not None:
            raise FakeAsyncOpenAI.next_side_effect
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=FakeAsyncOpenAI.default_description)
                )
            ]
        )


class FakeEmbedderAsyncOpenAI:
    """Deterministic async stub for OpenAI-compatible semantic chunking embeddings (zero API secrets)."""

    instances: list["FakeEmbedderAsyncOpenAI"] = []

    def __init__(self, *args, **kwargs):
        self.calls: list[dict] = []
        self.close = AsyncMock(return_value=None)
        self.embeddings = SimpleNamespace(
            create=AsyncMock(side_effect=self._create_embeddings)
        )
        FakeEmbedderAsyncOpenAI.instances.append(self)

    @staticmethod
    def _deterministic_vector(text: str, dim: int = 16) -> list[float]:
        vec = [0.0] * dim
        tokens = re.findall(r"[a-z0-9]+", text.lower()) or ["empty"]
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            bucket = digest[0] % dim
            sign = 1.0 if (digest[1] % 2 == 0) else -1.0
            vec[bucket] += sign
        norm = sum(v * v for v in vec) ** 0.5
        return [v / norm for v in vec] if norm > 0 else [1.0] + [0.0] * (dim - 1)

    async def _create_embeddings(self, **kwargs):
        self.calls.append(kwargs)
        raw_input = kwargs.get("input", [])
        texts = [raw_input] if isinstance(raw_input, str) else list(raw_input)
        data = [
            SimpleNamespace(index=idx, embedding=self._deterministic_vector(text))
            for idx, text in enumerate(texts)
        ]
        return SimpleNamespace(data=data)


class FakeHttpxStream:
    """Class-based context manager mimicking ``httpx.stream`` over in-memory bytes."""

    def __init__(
        self,
        body: bytes,
        status_code: int = 200,
        headers: dict[str, str] | None = None,
    ):
        self.body = body
        self.status_code = status_code
        self.headers_dict = headers or {}
        self._response: httpx.Response | None = None

    def __call__(self, method: str, url: str, **kwargs) -> "FakeHttpxStream":
        request = httpx.Request(method, url)
        self._response = httpx.Response(
            status_code=self.status_code,
            headers=self.headers_dict,
            request=request,
        )
        return self

    def __enter__(self) -> "FakeHttpxStream":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        return None

    @property
    def headers(self) -> httpx.Headers:
        assert self._response is not None
        return self._response.headers

    def raise_for_status(self) -> None:
        assert self._response is not None
        self._response.raise_for_status()

    def iter_bytes(self, chunk_size: int = 65536):
        for i in range(0, len(self.body), chunk_size):
            yield self.body[i : i + chunk_size]


def make_fake_httpx_stream(
    body: bytes,
    status_code: int = 200,
    headers: dict[str, str] | None = None,
) -> FakeHttpxStream:
    return FakeHttpxStream(body=body, status_code=status_code, headers=headers)


def load_and_chunk_with_assets(
    factory: FactoryChunker,
    target: Path | str,
    loader: FileLoader | None = None,
    document_id: UUID | None = None,
) -> ChunkResult:
    """Run FileLoader -> FactoryChunker and aggregate chunks, image assets, and tabular metadata."""
    file_loader = loader if loader is not None else FileLoader()
    chunks: list[DocumentChunk] = []
    image_assets: list[tuple[DocumentChunk, Image.Image]] = []
    tabular_tables: list[TabularTableMeta] = []
    with file_loader.load(target) as loaded_files:
        for loaded in loaded_files:
            doc_id = (
                document_id
                if (document_id is not None and len(loaded_files) == 1)
                else uuid4()
            )
            result = factory.factory_chunker(document_id=doc_id, loaded=loaded)
            chunks.extend(result.chunks)
            image_assets.extend(result.image_assets)
            tabular_tables.extend(result.tabular_tables)
    return ChunkResult(
        chunks=chunks,
        image_assets=image_assets,
        tabular_tables=tabular_tables,
    )


def load_and_chunk(
    factory: FactoryChunker,
    target: Path | str,
    loader: FileLoader | None = None,
    document_id: UUID | None = None,
) -> list[DocumentChunk]:
    """Run FileLoader -> FactoryChunker in the caller loop pattern."""
    return load_and_chunk_with_assets(
        factory=factory, target=target, loader=loader, document_id=document_id
    ).chunks


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def stub_vlm_client(monkeypatch):
    """Replace AsyncOpenAI in BaseChunker for every test — zero external LLM calls or secrets."""
    FakeAsyncOpenAI.instances = []
    FakeAsyncOpenAI.default_description = (
        "Bar chart comparing four retrieval pipeline metrics across categories. "
        "Bars show progressive gains from category one through category four. "
        "Main takeaway: performance improves consistently across stages."
    )
    FakeAsyncOpenAI.next_side_effect = None
    monkeypatch.setattr("modules.rag.chunkings.base.create_llm_client", FakeAsyncOpenAI)
    return FakeAsyncOpenAI


@pytest.fixture(autouse=True)
def stub_semantic_embedder_client(monkeypatch):
    """Replace AsyncOpenAI in OpenAICompatibleEmbedding for every test — zero API secrets in CI."""
    FakeEmbedderAsyncOpenAI.instances = []
    monkeypatch.setattr(
        "modules.rag.chunkings.semantic_embedding.create_embedder_client",
        FakeEmbedderAsyncOpenAI,
    )
    return FakeEmbedderAsyncOpenAI


@pytest.fixture(scope="module")
def factory() -> FactoryChunker:
    """Initialize FactoryChunker once per module to reuse heavy Docling & embedding models."""
    return FactoryChunker(max_tokens=512, merge_peers=True)


# ---------------------------------------------------------------------------
# 1. Initialization & Pipeline Configuration Safety
# ---------------------------------------------------------------------------


def test_factory_init_wires_chunkers_and_never_enables_local_vlm(factory: FactoryChunker):
    assert not hasattr(factory, "loader")
    assert isinstance(factory.docling_image_table, PDFChunker)
    assert isinstance(factory.docling_image_only, PDFChunker)
    assert isinstance(factory.docling_table_only, PDFChunker)
    assert isinstance(factory.docling_layout_only, PDFChunker)
    assert isinstance(factory.md_chunker, MDChunker)
    assert isinstance(factory.txt_chunker, TXTChunker)
    assert isinstance(factory.code_chunker, CodeChunker)
    assert isinstance(factory.tabular_chunker, TabularChunker)
    assert factory.tabular_chunker.extract_images is True
    assert factory.txt_chunker.semantic_chunker is not None

    expected_opts = {
        "docling_image_table": (True, True, True),
        "docling_image_only": (True, False, True),
        "docling_table_only": (False, True, False),
        "docling_layout_only": (False, False, False),
    }
    for attr_name, (do_ocr, do_tbl, gen_imgs) in expected_opts.items():
        chunker: PDFChunker = getattr(factory, attr_name)
        opts = chunker.converter.format_to_options[InputFormat.PDF].pipeline_options
        # Critical: never enable Docling's built-in local HuggingFace VLM
        assert opts.do_picture_description is False
        assert opts.do_ocr is do_ocr
        assert opts.do_table_structure is do_tbl
        assert opts.generate_picture_images is gen_imgs


# ---------------------------------------------------------------------------
# 2. File Type Detection Edge Cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("file_input", "expected"),
    [
        ("report.pdf", "pdf"),
        ("REPORT.PDF", "pdf"),
        (Path("nested/folder/notes.MD"), "md"),
        ("guide.markdown", "markdown"),
        ("readme.TxT", "txt"),
        ("src/service.py", "py"),
        ("web/payment.ts", "ts"),
        ("config/settings.yaml", "yaml"),
        ("archive.v2.final.PDF", "pdf"),
        ("folder with spaces/My File (1).pdf", "pdf"),
        ("Makefile", "unknown"),
        (Path("README"), "unknown"),
        (".env", "unknown"),
        (".gitignore", "unknown"),
        ("trailing_dot.", "unknown"),
        ("", "unknown"),
    ],
)
def test_detect_file_type_edge_cases(
    factory: FactoryChunker, file_input: Path | str, expected: str
):
    assert factory.detect_file_type(file_input) == expected


# ---------------------------------------------------------------------------
# 3. PDF Triage — Happy Paths, Boundaries, and Sad Paths
# ---------------------------------------------------------------------------


def test_pdf_triage_routes_all_four_categories(factory: FactoryChunker, tmp_path: Path):
    text_pdf = make_text_only_pdf(tmp_path / "text_only.pdf")
    table_pdf = make_table_only_pdf(tmp_path / "table_only.pdf")
    image_pdf = make_image_only_pdf(tmp_path / "image_only.pdf")
    both_pdf = make_image_and_table_pdf(tmp_path / "image_and_table.pdf")
    multipage_both_pdf = make_multipage_table_and_image_pdf(tmp_path / "multipage_both.pdf")

    assert factory.pdf_triage(text_pdf) == PDFTriage.FAST_CHUNKING
    assert factory.pdf_triage(table_pdf) == PDFTriage.DOCLING_TABLE_ONLY
    assert factory.pdf_triage(image_pdf) == PDFTriage.DOCLING_IMAGE_ONLY
    assert factory.pdf_triage(both_pdf) == PDFTriage.DOCLING_IMAGE_TABLE
    assert factory.pdf_triage(multipage_both_pdf) == PDFTriage.DOCLING_IMAGE_TABLE


def test_pdf_triage_50_char_threshold_and_blank_pages(factory: FactoryChunker, tmp_path: Path):
    # 49 non-whitespace chars -> treated as scanned -> DOCLING_IMAGE_ONLY
    below_threshold = make_sparse_text_pdf(tmp_path / "chars_49.pdf", text="A" * 49)
    # Exactly 50 non-whitespace chars -> FAST_CHUNKING
    at_threshold = make_sparse_text_pdf(tmp_path / "chars_50.pdf", text="A" * 50)
    # Completely blank page (0 chars) -> DOCLING_IMAGE_ONLY
    blank_page = make_sparse_text_pdf(tmp_path / "blank.pdf", text="")
    # Uppercase .PDF extension is accepted
    upper_pdf = make_text_only_pdf(tmp_path / "UPPERCASE.PDF")

    assert factory.pdf_triage(below_threshold) == PDFTriage.DOCLING_IMAGE_ONLY
    assert factory.pdf_triage(at_threshold) == PDFTriage.FAST_CHUNKING
    assert factory.pdf_triage(blank_page) == PDFTriage.DOCLING_IMAGE_ONLY
    assert factory.pdf_triage(upper_pdf) == PDFTriage.FAST_CHUNKING


def test_pdf_triage_multipage_sparse_second_page_triggers_image_route(
    factory: FactoryChunker, tmp_path: Path
):
    pdf_path = tmp_path / "mixed_sparse.pdf"
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "Page one has plenty of readable text exceeding the fifty character threshold easily.")
    p2 = doc.new_page()
    p2.insert_text((72, 72), "Page 2")  # < 50 chars -> scanned page heuristic
    doc.save(pdf_path)
    doc.close()

    assert factory.pdf_triage(pdf_path) == PDFTriage.DOCLING_IMAGE_ONLY


@pytest.mark.parametrize("filename", ["notes.txt", "readme.md", "script.py", "no_extension"])
def test_pdf_triage_rejects_non_pdf_files(
    factory: FactoryChunker, tmp_path: Path, filename: str
):
    p = tmp_path / filename
    p.write_text("not a pdf", encoding="utf-8")
    with pytest.raises(ValueError, match="Expected a PDF file"):
        factory.pdf_triage(p)


def test_pdf_triage_sad_paths_missing_and_corrupt_pdf(
    factory: FactoryChunker, tmp_path: Path
):
    with pytest.raises(Exception):
        factory.pdf_triage(tmp_path / "does_not_exist.pdf")

    corrupt = tmp_path / "corrupt.pdf"
    corrupt.write_bytes(b"%PDF-1.4\nthis is corrupted garbage bytes!!!")
    with pytest.raises(Exception):
        factory.pdf_triage(corrupt)


# ---------------------------------------------------------------------------
# 4. End-to-End Factory Routing — Happy Paths
# ---------------------------------------------------------------------------


def test_factory_accepts_loaded_file_directly_without_file_loader(
    factory: FactoryChunker, tmp_path: Path
):
    md_path = tmp_path / "direct.md"
    md_path.write_text("# Direct\n\nPassed via LoadedFile directly.", encoding="utf-8")
    loaded = LoadedFile(
        local_path=md_path,
        source="https://storage.example.com/direct.md",
        content_hash="custom-precomputed-sha256",
        is_temp=False,
    )

    doc_id = uuid4()
    result = factory.factory_chunker(document_id=doc_id, loaded=loaded)
    chunks = result.chunks

    assert isinstance(result, ChunkResult)
    assert len(chunks) >= 1
    assert result.image_assets == []
    assert result.tabular_tables == []
    assert all(c.document_id == doc_id for c in chunks)
    assert all(c.metadata.source == "https://storage.example.com/direct.md" for c in chunks)
    assert all(c.metadata.content_hash == "custom-precomputed-sha256" for c in chunks)


def test_factory_chunks_simple_text_pdf_via_fast_md_route(
    factory: FactoryChunker, tmp_path: Path, stub_vlm_client
):
    pdf_path = make_text_only_pdf(tmp_path / "simple_guide.pdf")
    expected_hash = sha256_file(pdf_path)

    chunks = load_and_chunk(factory, pdf_path)

    assert len(chunks) >= 1
    assert all(isinstance(c, DocumentChunk) for c in chunks)
    assert all(c.type == "text" for c in chunks)
    assert all(c.asset_metadata is None for c in chunks)
    assert all(c.metadata.source == str(pdf_path) for c in chunks)
    assert all(c.metadata.content_hash == expected_hash for c in chunks)
    assert any("Hybrid Retrieval Architecture" in (c.content or "") for c in chunks)
    assert_doubly_linked(chunks)
    # Fast PDF route must never instantiate or call VLM
    assert stub_vlm_client.instances == []


def test_factory_routes_multicolumn_text_pdf_to_docling_layout_only(
    factory: FactoryChunker, tmp_path: Path, stub_vlm_client, monkeypatch
):
    one_col_pdf = make_text_only_pdf(tmp_path / "one_col.pdf")
    two_col_pdf = tmp_path / "two_col.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    # Left column
    page.insert_textbox(
        pymupdf.Rect(50, 100, 285, 400),
        "1 Introduction to Column Segmentation\n\n"
        "Multi-column layouts require layout-aware reading order so paragraphs stay under "
        "their proper section heading without leaking across adjacent columns.",
        fontsize=11,
    )
    # Right column (side-by-side)
    page.insert_textbox(
        pymupdf.Rect(320, 100, 560, 400),
        "2 Retrieval Architecture\n\n"
        "Hybrid retrieval combines lexical matching and dense vector search using "
        "reciprocal rank fusion to improve recall across heterogeneous documents.",
        fontsize=11,
    )
    doc.save(two_col_pdf)
    doc.close()

    assert factory.is_multi_column_pdf(one_col_pdf) is False
    assert factory.is_multi_column_pdf(two_col_pdf) is True
    assert factory.pdf_triage(two_col_pdf) == PDFTriage.FAST_CHUNKING

    # MDChunker must NOT be called for multi-column PDFs
    monkeypatch.setattr(
        factory.md_chunker,
        "chunk",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("MDChunker should not handle multi-column PDFs")
        ),
    )

    chunks = load_and_chunk(factory, two_col_pdf)

    assert len(chunks) >= 1
    assert all(isinstance(c, DocumentChunk) for c in chunks)
    assert all(c.metadata.source == str(two_col_pdf) for c in chunks)
    assert any("Hybrid retrieval" in (c.content or "") for c in chunks)
    assert stub_vlm_client.instances == []


def test_factory_chunks_table_only_pdf_without_vlm_call(
    factory: FactoryChunker, tmp_path: Path, stub_vlm_client
):
    pdf_path = make_table_only_pdf(tmp_path / "Quarterly Benchmark Report.pdf")
    expected_hash = sha256_file(pdf_path)

    chunks = load_and_chunk(factory, pdf_path)

    assert len(chunks) >= 1
    assert all(isinstance(c, DocumentChunk) for c in chunks)
    assert all(c.metadata.source == str(pdf_path) for c in chunks)
    assert all(c.metadata.content_hash == expected_hash for c in chunks)

    table_chunks = [c for c in chunks if c.type == "table"]
    assert len(table_chunks) >= 1
    for tc in table_chunks:
        assert tc.asset_metadata is not None
        assert len(tc.asset_metadata.bbox) == 4
        assert BUCKET_SAFE_ASSET_ID_RE.match(tc.asset_metadata.asset_id)
        assert tc.asset_metadata.asset_id.startswith(
            f"quarterly-benchmark-report_{expected_hash[:12]}_"
        )

    # Table-only route has generate_picture_images=False -> zero VLM calls
    assert stub_vlm_client.instances == []


def test_factory_chunks_image_only_pdf_without_real_llm_or_local_vlm(
    factory: FactoryChunker, tmp_path: Path, stub_vlm_client
):
    pdf_path = make_image_only_pdf(tmp_path / "Test Diagram & Chart.pdf")
    expected_hash = sha256_file(pdf_path)

    doc_id = uuid4()
    result = load_and_chunk_with_assets(factory, pdf_path, document_id=doc_id)
    chunks = result.chunks
    image_pairs = result.image_assets
    assert result.tabular_tables == []

    assert len(chunks) >= 1
    assert all(c.metadata.source == str(pdf_path) for c in chunks)
    assert all(c.metadata.content_hash == expected_hash for c in chunks)
    assert {c.document_id for c in chunks} == {doc_id}

    image_chunks = [c for c in chunks if c.type == "image"]
    assert len(image_chunks) >= 1
    assert len(image_pairs) == len(image_chunks)
    for (pair_chunk, pair_img), img_chunk in zip(image_pairs, image_chunks):
        assert pair_chunk is img_chunk
        assert isinstance(pair_img, Image.Image)
        assert pair_img.size[0] >= 100 and pair_img.size[1] >= 100
    for img_chunk in image_chunks:
        assert isinstance(img_chunk.id, UUID)
        assert img_chunk.content == stub_vlm_client.default_description
        assert img_chunk.metadata.path is not None
        assert img_chunk.embed_text == (
            f"{img_chunk.metadata.path}\n{stub_vlm_client.default_description}"
        )
        assert img_chunk.metadata.page == 1
        assert img_chunk.asset_metadata is not None
        assert len(img_chunk.asset_metadata.bbox) == 4
        assert BUCKET_SAFE_ASSET_ID_RE.match(img_chunk.asset_metadata.asset_id)
        assert img_chunk.asset_metadata.asset_id.startswith(
            f"test-diagram-chart_{expected_hash[:12]}_"
        )

    # Verify our stubbed VLM received a real base64 PNG image and closed cleanly
    assert len(stub_vlm_client.instances) == 1
    vlm_instance = stub_vlm_client.instances[0]
    assert len(vlm_instance.calls) == len(image_chunks)
    vlm_instance.close.assert_awaited_once()

    image_payload_url = vlm_instance.calls[0]["messages"][0]["content"][1]["image_url"]["url"]
    assert image_payload_url.startswith("data:image/png;base64,")
    decoded = base64.b64decode(image_payload_url.split(",", 1)[1])
    with Image.open(io.BytesIO(decoded)) as cropped:
        assert cropped.size[0] >= 100
        assert cropped.size[1] >= 100


def test_factory_chunks_image_and_table_pdf_produces_both_assets(
    factory: FactoryChunker, tmp_path: Path, stub_vlm_client
):
    pdf_path = make_image_and_table_pdf(tmp_path / "Combined Table & Image.pdf")
    expected_hash = sha256_file(pdf_path)

    chunks = load_and_chunk(factory, pdf_path)

    table_chunks = [c for c in chunks if c.type == "table"]
    image_chunks = [c for c in chunks if c.type == "image"]
    assert len(table_chunks) >= 1
    assert len(image_chunks) >= 1

    asset_ids = [
        c.asset_metadata.asset_id
        for c in chunks
        if c.asset_metadata is not None
    ]
    # Every asset ID must be unique and bucket-safe
    assert len(asset_ids) == len(set(asset_ids))
    assert all(BUCKET_SAFE_ASSET_ID_RE.match(aid) for aid in asset_ids)
    assert all(c.metadata.content_hash == expected_hash for c in chunks)

    assert len(stub_vlm_client.instances) == 1
    stub_vlm_client.instances[0].close.assert_awaited_once()


@pytest.mark.parametrize("ext", [".md", ".markdown"])
def test_factory_chunks_markdown_files(
    factory: FactoryChunker, tmp_path: Path, ext: str
):
    md_path = tmp_path / f"architecture{ext}"
    md_path.write_text(
        "# Platform Guide\n\n"
        "Introductory overview of the RAG ingestion system.\n\n"
        "## Chunking Strategy\n\n"
        "Markdown files preserve heading hierarchy in metadata paths.\n\n"
        "### Metadata Links\n\n"
        "Adjacent chunks are doubly linked via prev_id and next_id.\n",
        encoding="utf-8",
    )
    expected_hash = sha256_file(md_path)

    chunks = load_and_chunk(factory, md_path)

    assert len(chunks) >= 2
    assert all(c.type == "text" for c in chunks)
    assert all(c.metadata.page == 1 for c in chunks)
    assert all(c.metadata.source == str(md_path) for c in chunks)
    assert all(c.metadata.content_hash == expected_hash for c in chunks)
    assert all(c.asset_metadata is None for c in chunks)
    assert any(c.metadata.path and "Platform Guide" in c.metadata.path for c in chunks)
    assert_doubly_linked(chunks)


def test_factory_chunks_plain_txt_with_semantic_splitter(
    factory: FactoryChunker, tmp_path: Path
):
    txt_path = tmp_path / "notes.txt"
    txt_path.write_text(
        "Vector databases store dense numerical embeddings for fast nearest-neighbor retrieval. "
        "Cosine similarity and dot product measure semantic closeness between query and document vectors. "
        "Meanwhile, sourdough bread fermentation relies on wild yeast and lactic acid bacteria. "
        "Long cold proofing develops complex flavor and improves gluten extensibility before baking.",
        encoding="utf-8",
    )
    expected_hash = sha256_file(txt_path)

    chunks = load_and_chunk(factory, txt_path)

    assert len(chunks) >= 1
    assert all(c.type == "text" for c in chunks)
    assert all(c.metadata.page == 1 for c in chunks)
    assert all(c.metadata.path is None for c in chunks)
    assert all(c.metadata.source == str(txt_path) for c in chunks)
    assert all(c.metadata.content_hash == expected_hash for c in chunks)
    assert all(c.asset_metadata is None for c in chunks)
    assert_doubly_linked(chunks)


@pytest.mark.parametrize(
    ("filename", "source_code"),
    [
        (
            "service.py",
            "def add(a: int, b: int) -> int:\n    return a + b\n\n"
            "def multiply(a: int, b: int) -> int:\n    return a * b\n",
        ),
        (
            "payment.ts",
            "export interface Payment {\n  id: string;\n  amount: number;\n}\n\n"
            "export function formatTotal(p: Payment): string {\n  return `$${p.amount.toFixed(2)}`;\n}\n",
        ),
    ],
)
def test_factory_chunks_code_files(
    factory: FactoryChunker, tmp_path: Path, filename: str, source_code: str
):
    code_path = tmp_path / filename
    code_path.write_text(source_code, encoding="utf-8")
    expected_hash = sha256_file(code_path)

    chunks = load_and_chunk(factory, code_path)

    assert len(chunks) >= 1
    assert all(c.type == "code" for c in chunks)
    assert all(c.metadata.page == 1 for c in chunks)
    assert all(c.metadata.path is None for c in chunks)
    assert all(c.metadata.source == str(code_path) for c in chunks)
    assert all(c.metadata.content_hash == expected_hash for c in chunks)
    assert all(c.asset_metadata is None for c in chunks)
    assert len({c.document_id for c in chunks}) == 1
    assert_doubly_linked(chunks)


def test_factory_chunks_csv_and_excel_with_attached_image(
    factory: FactoryChunker, tmp_path: Path, monkeypatch, stub_vlm_client
):
    monkeypatch.setattr(factory.tabular_chunker, "duckdb_path", tmp_path / "factory.duckdb")

    # 1. CSV route
    csv_path = tmp_path / "sales.csv"
    csv_path.write_text("region,revenue\nNorth,1200\nSouth,950\n", encoding="utf-8")
    csv_chunks = load_and_chunk(factory, csv_path)

    assert len(csv_chunks) >= 2
    assert len({c.document_id for c in csv_chunks}) == 1
    assert all(c.metadata.content_hash == sha256_file(csv_path) for c in csv_chunks)
    assert any(c.type == "table" for c in csv_chunks)
    assert stub_vlm_client.instances == []

    # 2. Excel route with table + attached image (enriches via stubbed VLM, zero API secrets)
    xlsx_path = tmp_path / "Quarterly Deck.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "Overview"
    ws.append(["metric", "value"])
    ws.append(["ARR", 150000])
    ws["B5"] = "Figure 1: Revenue Trend"
    ws.add_image(XLImage(io.BytesIO(make_png_bytes(240, 180))), "B6")
    wb.save(xlsx_path)

    xlsx_result = load_and_chunk_with_assets(factory, xlsx_path)
    xlsx_chunks = xlsx_result.chunks
    xlsx_image_pairs = xlsx_result.image_assets

    assert len({c.document_id for c in xlsx_chunks}) == 1
    assert all(c.metadata.content_hash == sha256_file(xlsx_path) for c in xlsx_chunks)
    assert any(c.type == "table" for c in xlsx_chunks)
    assert len(xlsx_result.tabular_tables) == 1
    tbl_meta = xlsx_result.tabular_tables[0]
    assert tbl_meta.sheet_name == "Overview"
    assert tbl_meta.row_count == 1
    assert tbl_meta.column_count == 2
    assert [c["name"] for c in tbl_meta.columns_schema] == ["metric", "value"]
    assert tbl_meta.chunk_id in {c.id for c in xlsx_chunks}
    image_chunks = [c for c in xlsx_chunks if c.type == "image"]
    assert len(image_chunks) == 1
    assert len(xlsx_image_pairs) == 1
    assert xlsx_image_pairs[0][0] is image_chunks[0]
    assert isinstance(xlsx_image_pairs[0][1], Image.Image)
    assert xlsx_image_pairs[0][1].size == (240, 180)
    assert image_chunks[0].content == stub_vlm_client.default_description
    assert len(stub_vlm_client.instances) == 1
    stub_vlm_client.instances[0].close.assert_awaited_once()


def test_factory_bulk_nested_directory_ingestion(
    factory: FactoryChunker, tmp_path: Path, stub_vlm_client
):
    docs_dir = tmp_path / "bulk_docs"
    sub_dir = docs_dir / "nested"
    sub_dir.mkdir(parents=True)

    md_file = docs_dir / "01_readme.md"
    md_file.write_text("# Overview\n\nBulk directory ingestion test content.", encoding="utf-8")

    txt_file = docs_dir / "02_summary.txt"
    txt_file.write_text("Plain text document included inside the bulk folder.", encoding="utf-8")

    py_file = sub_dir / "03_helper.py"
    py_file.write_text("def greet(name: str) -> str:\n    return f'Hello, {name}'\n", encoding="utf-8")

    pdf_file = make_text_only_pdf(sub_dir / "04_simple.pdf")

    chunks = load_and_chunk(factory, docs_dir)

    sources = {c.metadata.source for c in chunks}
    assert sources == {str(md_file), str(txt_file), str(py_file), str(pdf_file)}

    types = {c.type for c in chunks}
    assert {"text", "code"}.issubset(types)

    # Every file's chunks carry that file's exact SHA-256 content_hash and a unique per-file document_id
    expected_hashes = {
        str(p): sha256_file(p) for p in (md_file, txt_file, py_file, pdf_file)
    }
    doc_ids_by_source: dict[str, set[UUID]] = {}
    for chunk in chunks:
        assert chunk.metadata.content_hash == expected_hashes[chunk.metadata.source]
        assert isinstance(chunk.document_id, UUID)
        doc_ids_by_source.setdefault(chunk.metadata.source, set()).add(chunk.document_id)

    assert all(len(ids) == 1 for ids in doc_ids_by_source.values())
    assert len({next(iter(ids)) for ids in doc_ids_by_source.values()}) == 4

    assert stub_vlm_client.instances == []


def test_factory_url_ingestion_preserves_source_and_cleans_up_temp_file(
    factory: FactoryChunker, tmp_path: Path, monkeypatch
):
    temp_download_dir = tmp_path / "url_tmp"
    loader = FileLoader(temp_dir=temp_download_dir)

    md_bytes = b"# Remote Guide\n\nFetched over HTTPS with presigned query parameters.\n"
    expected_hash = hashlib.sha256(md_bytes).hexdigest()
    url = "https://storage.example.com/docs/Remote%20Guide.md?token=abc&sig=xyz"

    monkeypatch.setattr(
        "modules.rag.ingestions.loader.httpx.stream",
        make_fake_httpx_stream(md_bytes, headers={"content-type": "text/markdown"}),
    )

    chunks = load_and_chunk(factory, url, loader=loader)

    assert len(chunks) >= 1
    assert all(c.type == "text" for c in chunks)
    assert all(c.metadata.source == url for c in chunks)
    assert all(c.metadata.content_hash == expected_hash for c in chunks)
    # Temp download file must be cleaned up when LoadedFileSession exits
    assert list(temp_download_dir.iterdir()) == []


def test_factory_extensionless_url_resolved_from_content_type_header(
    factory: FactoryChunker, tmp_path: Path, monkeypatch
):
    temp_download_dir = tmp_path / "mime_tmp"
    loader = FileLoader(temp_dir=temp_download_dir)

    pdf_path = make_text_only_pdf(tmp_path / "origin.pdf")
    pdf_bytes = pdf_path.read_bytes()
    url = "https://cdn.example.com/download/document-12345"

    monkeypatch.setattr(
        "modules.rag.ingestions.loader.httpx.stream",
        make_fake_httpx_stream(
            pdf_bytes,
            headers={"content-type": "application/pdf; charset=binary"},
        ),
    )

    chunks = load_and_chunk(factory, url, loader=loader)

    assert len(chunks) >= 1
    assert all(c.metadata.source == url for c in chunks)
    assert all(c.metadata.content_hash == hashlib.sha256(pdf_bytes).hexdigest() for c in chunks)
    assert list(temp_download_dir.iterdir()) == []


# ---------------------------------------------------------------------------
# 5. Edge Cases
# ---------------------------------------------------------------------------


def test_small_non_meaningful_image_in_pdf_skips_vlm_call(
    factory: FactoryChunker, tmp_path: Path, stub_vlm_client
):
    """Tiny icon (<100x100) triggers DOCLING_IMAGE_ONLY triage but is filtered by _is_meaningful_image."""
    pdf_path = make_image_only_pdf(tmp_path / "tiny_icon.pdf", width=24, height=24)

    assert factory.pdf_triage(pdf_path) == PDFTriage.DOCLING_IMAGE_ONLY
    chunks = load_and_chunk(factory, pdf_path)

    assert all(c.type != "image" for c in chunks)
    assert len(chunks) >= 1
    # No meaningful images -> VLM must never be called
    assert stub_vlm_client.instances == []


def test_identical_content_under_different_names_shares_content_hash(
    factory: FactoryChunker, tmp_path: Path
):
    content = "# Deduplication Check\n\nSame bytes should yield the same file content_hash."
    file_a = tmp_path / "copy_one.md"
    file_b = tmp_path / "copy_two.md"
    file_c = tmp_path / "modified.md"
    file_a.write_text(content, encoding="utf-8")
    file_b.write_text(content, encoding="utf-8")
    file_c.write_text(content + " Extra edit.", encoding="utf-8")

    chunks_a = load_and_chunk(factory, file_a)
    chunks_b = load_and_chunk(factory, file_b)
    chunks_c = load_and_chunk(factory, file_c)

    assert chunks_a[0].metadata.content_hash == chunks_b[0].metadata.content_hash
    assert chunks_a[0].metadata.content_hash != chunks_c[0].metadata.content_hash


def test_empty_directory_and_empty_supported_files_return_empty_list(
    factory: FactoryChunker, tmp_path: Path
):
    empty_dir = tmp_path / "empty_folder"
    empty_dir.mkdir()
    assert load_and_chunk(factory, empty_dir) == []

    for name, body in [
        ("empty.txt", ""),
        ("whitespace.txt", "   \n\t\n  "),
        ("empty.md", ""),
        ("whitespace.md", "   \n  "),
        ("empty.py", ""),
    ]:
        p = tmp_path / name
        p.write_text(body, encoding="utf-8")
        assert load_and_chunk(factory, p) == []


def test_long_url_over_500_chars_is_truncated_safely(
    factory: FactoryChunker, tmp_path: Path, monkeypatch
):
    temp_download_dir = tmp_path / "long_url_tmp"
    loader = FileLoader(temp_dir=temp_download_dir)

    md_bytes = b"# Long URL Test\n\nMetadata source must truncate cleanly at 500 chars.\n"
    long_url = "https://example.com/files/doc.md?token=" + ("x" * 600)
    assert len(long_url) > 500

    monkeypatch.setattr(
        "modules.rag.ingestions.loader.httpx.stream",
        make_fake_httpx_stream(md_bytes, headers={"content-type": "text/markdown"}),
    )

    chunks = load_and_chunk(factory, long_url, loader=loader)

    assert len(chunks) >= 1
    assert all(len(c.metadata.source) == 500 for c in chunks)
    assert all(c.metadata.source == long_url[:500] for c in chunks)
    assert list(temp_download_dir.iterdir()) == []


def test_vlm_empty_description_response_handled_gracefully(
    factory: FactoryChunker, tmp_path: Path, stub_vlm_client
):
    stub_vlm_client.default_description = "   \n  "
    pdf_path = make_image_only_pdf(tmp_path / "empty_vlm_reply.pdf")

    chunks = load_and_chunk(factory, pdf_path)

    image_chunks = [c for c in chunks if c.type == "image"]
    assert len(image_chunks) >= 1
    assert image_chunks[0].content is None
    assert image_chunks[0].asset_metadata is not None
    assert len(stub_vlm_client.instances) == 1
    stub_vlm_client.instances[0].close.assert_awaited_once()


def test_factory_reuse_has_no_state_leakage_across_calls_and_errors(
    factory: FactoryChunker, tmp_path: Path
):
    md_file = tmp_path / "first.md"
    md_file.write_text("# First\n\nAlpha content.", encoding="utf-8")
    bad_file = tmp_path / "unsupported.docx"
    bad_file.write_text("unsupported content", encoding="utf-8")
    table_pdf = make_table_only_pdf(tmp_path / "repeat_table.pdf")

    first = load_and_chunk(factory, md_file)
    with pytest.raises(ValueError, match="Unsupported file type"):
        load_and_chunk(factory, bad_file)
    run_1 = load_and_chunk(factory, table_pdf)
    run_2 = load_and_chunk(factory, table_pdf)

    assert all(c.metadata.source == str(md_file) for c in first)
    assert all(c.metadata.source == str(table_pdf) for c in run_1)
    # asset_counter must reset per call (both runs start at _001)
    ids_1 = [c.asset_metadata.asset_id for c in run_1 if c.asset_metadata]
    ids_2 = [c.asset_metadata.asset_id for c in run_2 if c.asset_metadata]
    assert ids_1 == ids_2
    assert ids_1[0].endswith("_001")


# ---------------------------------------------------------------------------
# 6. Sad Paths
# ---------------------------------------------------------------------------


def test_factory_raises_file_not_found_for_missing_path(
    factory: FactoryChunker, tmp_path: Path
):
    with pytest.raises(FileNotFoundError, match="Path not found"):
        load_and_chunk(factory, tmp_path / "missing_file.md")


@pytest.mark.parametrize("filename", ["slides.pptx", "book.epub", "doc.docx", "README"])
def test_factory_raises_value_error_for_unsupported_file_types(
    factory: FactoryChunker, tmp_path: Path, filename: str
):
    p = tmp_path / filename
    p.write_text("some content", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported file type"):
        load_and_chunk(factory, p)


def test_factory_directory_fails_fast_when_containing_unsupported_file(
    factory: FactoryChunker, tmp_path: Path
):
    mixed_dir = tmp_path / "mixed_bad"
    mixed_dir.mkdir()
    (mixed_dir / "valid.md").write_text("# Valid\n\nGood markdown.", encoding="utf-8")
    (mixed_dir / "bad.bin").write_bytes(b"\x00\x01\x02\x03")

    with pytest.raises(ValueError, match="Unsupported file type 'bin'"):
        load_and_chunk(factory, mixed_dir)


def test_factory_raises_on_corrupt_pdf(factory: FactoryChunker, tmp_path: Path):
    corrupt_pdf = tmp_path / "broken.pdf"
    corrupt_pdf.write_bytes(b"not a valid pdf payload")

    with pytest.raises(Exception):
        load_and_chunk(factory, corrupt_pdf)


@pytest.mark.parametrize("status_code", [404, 500])
def test_factory_url_http_error_propagates_and_leaves_no_temp_files(
    factory: FactoryChunker, tmp_path: Path, monkeypatch, status_code: int
):
    temp_download_dir = tmp_path / f"err_{status_code}"
    temp_download_dir.mkdir()
    loader = FileLoader(temp_dir=temp_download_dir)
    monkeypatch.setattr(
        "modules.rag.ingestions.loader.httpx.stream",
        make_fake_httpx_stream(b"error", status_code=status_code),
    )

    with pytest.raises(httpx.HTTPStatusError):
        load_and_chunk(factory, "https://example.com/missing.pdf", loader=loader)

    assert list(temp_download_dir.iterdir()) == []


def test_factory_url_unsupported_type_still_cleans_up_temp_file(
    factory: FactoryChunker, tmp_path: Path, monkeypatch
):
    temp_download_dir = tmp_path / "unsupported_url_tmp"
    loader = FileLoader(temp_dir=temp_download_dir)
    monkeypatch.setattr(
        "modules.rag.ingestions.loader.httpx.stream",
        make_fake_httpx_stream(b"PK\x03\x04fakezip", headers={"content-type": "application/zip"}),
    )

    with pytest.raises(ValueError, match="Unsupported file type 'zip'"):
        load_and_chunk(factory, "https://example.com/archive.zip", loader=loader)

    assert list(temp_download_dir.iterdir()) == []


@pytest.mark.parametrize(
    "error_factory",
    [
        lambda: RateLimitError(
            message="Rate limit exceeded",
            response=httpx.Response(429, request=httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")),
            body=None,
        ),
        lambda: APIConnectionError(
            request=httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
        ),
    ],
)
def test_factory_propagates_vlm_errors_and_closes_client(
    factory: FactoryChunker, tmp_path: Path, stub_vlm_client, error_factory
):
    stub_vlm_client.next_side_effect = error_factory()
    pdf_path = make_image_only_pdf(tmp_path / "vlm_failure.pdf")

    with pytest.raises(type(stub_vlm_client.next_side_effect)):
        load_and_chunk(factory, pdf_path)

    assert len(stub_vlm_client.instances) == 1
    stub_vlm_client.instances[0].close.assert_awaited_once()
