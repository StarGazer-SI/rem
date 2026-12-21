import asyncio
from io import BytesIO
from pathlib import Path

from docx import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
import pymupdf

from exceptions.app_exception import BadRequestException

MAX_IMPORT_BYTES = 15 * 1024 * 1024  # 15 MB ceiling for office file import
ALLOWED_IMPORT_EXTENSIONS: frozenset[str] = frozenset({"docx", "pdf", "txt", "md"})


def _docx_paragraph_to_markdown(p: Paragraph) -> str:
    text = (p.text or "").strip()
    if not text:
        return ""
    style_name = (getattr(p.style, "name", None) or "").lower()
    if "title" in style_name:
        return f"# {text}"
    if style_name.startswith("heading"):
        digits = "".join(ch for ch in style_name if ch.isdigit())
        level = min(max(int(digits) if digits else 1, 1), 4)
        return f"{'#' * level} {text}"
    if "list bullet" in style_name:
        return f"- {text}"
    if "list number" in style_name:
        return f"1. {text}"
    return text


def _docx_table_to_markdown(table: Table) -> str:
    rows: list[list[str]] = []
    for row in table.rows:
        cells = [
            (cell.text or "").replace("\n", " ").replace("|", "\\|").strip()
            for cell in row.cells
        ]
        if any(cells):
            rows.append(cells)
    if not rows:
        return ""
    col_count = max(len(r) for r in rows)
    header = rows[0] + [""] * (col_count - len(rows[0]))
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in range(col_count)) + " |",
    ]
    for r in rows[1:]:
        padded = r + [""] * (col_count - len(r))
        lines.append("| " + " | ".join(padded) + " |")
    return "\n".join(lines)


def _import_docx_sync(raw_bytes: bytes) -> tuple[str, list[tuple[bytes, str, str]]]:
    """Convert .docx bytes into clean semantic Markdown plus any extracted embedded images."""
    doc = DocxDocument(BytesIO(raw_bytes))
    blocks: list[str] = []

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            md = _docx_paragraph_to_markdown(Paragraph(child, doc))
            if md:
                blocks.append(md)
        elif isinstance(child, CT_Tbl):
            md = _docx_table_to_markdown(Table(child, doc))
            if md:
                blocks.append(md)

    # Extract embedded media images from the docx package if present
    extracted_images: list[tuple[bytes, str, str]] = []
    seen_parts: set[str] = set()
    for rel in doc.part.rels.values():
        if "image" not in str(rel.reltype).lower():
            continue
        part = rel.target_part
        partname = str(getattr(part, "partname", ""))
        if partname in seen_parts:
            continue
        seen_parts.add(partname)
        blob = getattr(part, "blob", None)
        content_type = str(getattr(part, "content_type", "image/png") or "image/png")
        if blob and content_type.startswith("image/"):
            fname = Path(partname).name or f"image_{len(extracted_images) + 1}.png"
            extracted_images.append((blob, fname, content_type))

    return "\n\n".join(blocks).strip(), extracted_images


def _import_pdf_sync(raw_bytes: bytes) -> tuple[str, list[tuple[bytes, str, str]]]:
    """Extract clean readable Markdown paragraphs from a PDF using PyMuPDF."""
    pdf = pymupdf.open(stream=raw_bytes, filetype="pdf")
    try:
        page_blocks: list[str] = []
        for idx, page in enumerate(pdf, start=1):
            txt = (page.get_text("text") or "").strip()
            if txt:
                if len(pdf) > 1:
                    page_blocks.append(f"## Page {idx}\n\n{txt}")
                else:
                    page_blocks.append(txt)
        return "\n\n".join(page_blocks).strip(), []
    finally:
        pdf.close()


async def import_office_file_to_markdown(
    *,
    filename: str,
    raw_bytes: bytes,
) -> tuple[str, list[tuple[bytes, str, str]]]:
    """Parse an uploaded ``.docx``, ``.pdf``, ``.txt``, or ``.md`` file into Markdown + extracted images."""
    if not raw_bytes:
        raise BadRequestException(
            message="Uploaded file is empty.",
            error_code="EMPTY_IMPORT_FILE",
        )
    if len(raw_bytes) > MAX_IMPORT_BYTES:
        raise BadRequestException(
            message=f"File exceeds maximum import size ({MAX_IMPORT_BYTES} bytes).",
            error_code="IMPORT_FILE_TOO_LARGE",
        )

    ext = Path(filename or "").suffix.lower().lstrip(".")
    if ext not in ALLOWED_IMPORT_EXTENSIONS:
        raise BadRequestException(
            message=f"Unsupported import file type '.{ext}'. Supported: .docx, .pdf, .txt, .md.",
            error_code="UNSUPPORTED_IMPORT_FORMAT",
        )

    if ext == "docx":
        return await asyncio.to_thread(_import_docx_sync, raw_bytes)
    if ext == "pdf":
        return await asyncio.to_thread(_import_pdf_sync, raw_bytes)
    return raw_bytes.decode("utf-8", errors="replace").strip(), []


__all__ = [
    "ALLOWED_IMPORT_EXTENSIONS",
    "MAX_IMPORT_BYTES",
    "import_office_file_to_markdown",
]
