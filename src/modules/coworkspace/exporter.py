import asyncio
from html import escape as html_escape
from io import BytesIO
import re
from typing import Literal

from docx import Document as DocxDocument
from docx.shared import Inches, Pt, RGBColor
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from exceptions.app_exception import BadRequestException
from modules.coworkspace.latex import latex_math_to_readable, normalize_latex_markdown

ExportFormat = Literal["docx", "pdf", "md"]

MAX_EXPORT_BYTES = 2 * 1024 * 1024  # 2 MB text cap before CPU-bound rendering

_FILENAME_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_UNORDERED_RE = re.compile(r"^\s*[-*+]\s+(.*)$")
_ORDERED_RE = re.compile(r"^\s*\d+\.\s+(.*)$")
_HR_RE = re.compile(r"^\s*([-*_])\1{2,}\s*$")
_IMAGE_BLOCK_RE = re.compile(r"^!\[([^\]]*)\]\(([^)\s]+)\)\s*$")
_INLINE_TOKEN_RE = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)")
_TABLE_SEP_RE = re.compile(r"^\s*\|?(\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$")


def build_export_filename(title: str, fmt: ExportFormat, version: int | None = None) -> str:
    """Create a safe ASCII download filename from a document title."""
    slug = _FILENAME_SAFE_RE.sub("_", (title or "document").strip()).strip("._-")
    if not slug:
        slug = "document"
    slug = slug[:80]
    suffix = f"_v{version}" if version is not None else ""
    return f"{slug}{suffix}.{fmt}"


def _parse_table_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _parse_markdown_blocks(markdown_text: str) -> list[dict]:
    """Lightweight, pure-Python Markdown block parser (including embedded images) for .docx & .pdf."""
    lines = (markdown_text or "").replace("\r\n", "\n").split("\n")
    blocks: list[dict] = []
    idx = 0
    n = len(lines)

    while idx < n:
        line = lines[idx]

        if not line.strip():
            idx += 1
            continue

        # Standalone embedded image block: ![caption](cowork-asset://<uuid>)
        img_match = _IMAGE_BLOCK_RE.match(line.strip())
        if img_match:
            blocks.append(
                {
                    "type": "image",
                    "alt": img_match.group(1).strip(),
                    "src": img_match.group(2).strip(),
                }
            )
            idx += 1
            continue

        # Fenced code block
        if line.strip().startswith("```"):
            lang = line.strip()[3:].strip()
            code_lines: list[str] = []
            idx += 1
            while idx < n and not lines[idx].strip().startswith("```"):
                code_lines.append(lines[idx])
                idx += 1
            if idx < n:
                idx += 1
            blocks.append({"type": "code", "lang": lang, "text": "\n".join(code_lines)})
            continue

        if _HR_RE.match(line):
            blocks.append({"type": "hr"})
            idx += 1
            continue

        h_match = _HEADING_RE.match(line)
        if h_match:
            blocks.append(
                {
                    "type": "heading",
                    "level": len(h_match.group(1)),
                    "text": h_match.group(2).strip(),
                }
            )
            idx += 1
            continue

        if "|" in line and idx + 1 < n and _TABLE_SEP_RE.match(lines[idx + 1]):
            header = _parse_table_row(line)
            rows: list[list[str]] = [header]
            idx += 2
            while idx < n and "|" in lines[idx] and lines[idx].strip():
                rows.append(_parse_table_row(lines[idx]))
                idx += 1
            blocks.append({"type": "table", "rows": rows})
            continue

        if line.lstrip().startswith(">"):
            quote_lines: list[str] = []
            while idx < n and lines[idx].lstrip().startswith(">"):
                quote_lines.append(lines[idx].lstrip()[1:].lstrip())
                idx += 1
            blocks.append({"type": "quote", "text": " ".join(quote_lines).strip()})
            continue

        u_match = _UNORDERED_RE.match(line)
        if u_match:
            items: list[str] = []
            while idx < n:
                m = _UNORDERED_RE.match(lines[idx])
                if not m:
                    break
                items.append(m.group(1).strip())
                idx += 1
            blocks.append({"type": "bullet_list", "items": items})
            continue

        o_match = _ORDERED_RE.match(line)
        if o_match:
            items = []
            while idx < n:
                m = _ORDERED_RE.match(lines[idx])
                if not m:
                    break
                items.append(m.group(1).strip())
                idx += 1
            blocks.append({"type": "numbered_list", "items": items})
            continue

        para_lines: list[str] = []
        while (
            idx < n
            and lines[idx].strip()
            and not _IMAGE_BLOCK_RE.match(lines[idx].strip())
            and not lines[idx].strip().startswith("```")
            and not _HEADING_RE.match(lines[idx])
            and not _UNORDERED_RE.match(lines[idx])
            and not _ORDERED_RE.match(lines[idx])
            and not _HR_RE.match(lines[idx])
            and not lines[idx].lstrip().startswith(">")
        ):
            if "|" in lines[idx] and idx + 1 < n and _TABLE_SEP_RE.match(lines[idx + 1]):
                break
            para_lines.append(lines[idx].strip())
            idx += 1
        blocks.append({"type": "paragraph", "text": " ".join(para_lines)})

    return blocks


def _normalize_image_for_export(raw_bytes: bytes) -> tuple[bytes, int, int] | None:
    """Convert any supported image (including WebP) into clean PNG bytes + `(w, h)`."""
    try:
        with PILImage.open(BytesIO(raw_bytes)) as img:
            w, h = img.size
            if w <= 0 or h <= 0:
                return None
            out = BytesIO()
            fmt = (img.format or "").upper()
            if fmt in {"PNG", "JPEG"}:
                return raw_bytes, w, h
            converted = img.convert("RGBA") if img.mode in ("RGBA", "LA", "P") else img.convert("RGB")
            converted.save(out, format="PNG")
            return out.getvalue(), w, h
    except Exception:
        return None


def _add_docx_inline_runs(paragraph, text: str) -> None:
    pos = 0
    for match in _INLINE_TOKEN_RE.finditer(text):
        if match.start() > pos:
            paragraph.add_run(text[pos : match.start()])
        token = match.group(0)
        if token.startswith("**") and token.endswith("**"):
            run = paragraph.add_run(token[2:-2])
            run.bold = True
        elif token.startswith("`") and token.endswith("`"):
            run = paragraph.add_run(token[1:-1])
            run.font.name = "Consolas"
            run.font.size = Pt(9.5)
        elif token.startswith("*") and token.endswith("*"):
            run = paragraph.add_run(token[1:-1])
            run.italic = True
        else:
            paragraph.add_run(token)
        pos = match.end()
    if pos < len(text):
        paragraph.add_run(text[pos:])


def _render_docx_sync(
    title: str,
    markdown_text: str,
    asset_bytes: dict[str, bytes] | None = None,
) -> bytes:
    """Synchronous CPU-bound Markdown (+ embedded images) -> DOCX conversion."""
    assets = asset_bytes or {}
    doc = DocxDocument()
    blocks = _parse_markdown_blocks(markdown_text)

    if not blocks or blocks[0].get("type") != "heading":
        doc.add_heading(title, level=0)

    for block in blocks:
        btype = block["type"]
        if btype == "heading":
            level = min(max(int(block["level"]), 1), 4)
            doc.add_heading(block["text"], level=level)
        elif btype == "paragraph":
            p = doc.add_paragraph()
            _add_docx_inline_runs(p, block["text"])
        elif btype == "image":
            raw_img = assets.get(block["src"])
            normalized = _normalize_image_for_export(raw_img) if raw_img else None
            if normalized is not None:
                img_bytes, w, h = normalized
                width_in = min(5.8, max(2.0, w / 110.0))
                doc.add_picture(BytesIO(img_bytes), width=Inches(width_in))
                if block["alt"]:
                    cap = doc.add_paragraph()
                    run = cap.add_run(block["alt"])
                    run.italic = True
                    run.font.size = Pt(9)
                    run.font.color.rgb = RGBColor(0x6B, 0x72, 0x80)
            elif block["alt"]:
                p = doc.add_paragraph()
                run = p.add_run(f"[Image: {block['alt']}]")
                run.italic = True
        elif btype == "quote":
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Pt(18)
            run = p.add_run(block["text"])
            run.italic = True
            run.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
        elif btype == "bullet_list":
            for item in block["items"]:
                p = doc.add_paragraph(style="List Bullet")
                _add_docx_inline_runs(p, item)
        elif btype == "numbered_list":
            for item in block["items"]:
                p = doc.add_paragraph(style="List Number")
                _add_docx_inline_runs(p, item)
        elif btype == "code":
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Pt(12)
            run = p.add_run(block["text"])
            run.font.name = "Consolas"
            run.font.size = Pt(9)
        elif btype == "table":
            rows = block["rows"]
            col_count = max(len(r) for r in rows)
            table = doc.add_table(rows=len(rows), cols=col_count)
            table.style = "Table Grid"
            for r_idx, row_vals in enumerate(rows):
                for c_idx in range(col_count):
                    cell_text = row_vals[c_idx] if c_idx < len(row_vals) else ""
                    cell = table.cell(r_idx, c_idx)
                    cell.text = ""
                    p = cell.paragraphs[0]
                    _add_docx_inline_runs(p, cell_text)
                    if r_idx == 0:
                        for run in p.runs:
                            run.bold = True
        elif btype == "hr":
            doc.add_paragraph("—" * 24)

    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _markdown_inline_to_reportlab_markup(text: str) -> str:
    parts: list[str] = []
    pos = 0
    for match in _INLINE_TOKEN_RE.finditer(text):
        if match.start() > pos:
            parts.append(html_escape(text[pos : match.start()]))
        token = match.group(0)
        if token.startswith("**") and token.endswith("**"):
            parts.append(f"<b>{html_escape(token[2:-2])}</b>")
        elif token.startswith("`") and token.endswith("`"):
            parts.append(f"<font name='Courier'>{html_escape(token[1:-1])}</font>")
        elif token.startswith("*") and token.endswith("*"):
            parts.append(f"<i>{html_escape(token[1:-1])}</i>")
        else:
            parts.append(html_escape(token))
        pos = match.end()
    if pos < len(text):
        parts.append(html_escape(text[pos:]))
    return "".join(parts)


def _render_pdf_sync(
    title: str,
    markdown_text: str,
    asset_bytes: dict[str, bytes] | None = None,
) -> bytes:
    """Synchronous pure-Python Markdown (+ embedded images) -> PDF conversion via ReportLab."""
    assets = asset_bytes or {}
    buf = BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=LETTER,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
        title=title,
    )
    styles = getSampleStyleSheet()
    body_style = styles["BodyText"]
    body_style.leading = 14
    caption_style = ParagraphStyle(
        "WorkspaceCaption",
        parent=body_style,
        fontSize=9,
        textColor=colors.HexColor("#6B7280"),
        fontName="Helvetica-Oblique",
    )
    quote_style = ParagraphStyle(
        "WorkspaceQuote",
        parent=body_style,
        leftIndent=18,
        textColor=colors.HexColor("#4B5563"),
        fontName="Helvetica-Oblique",
    )
    code_style = ParagraphStyle(
        "WorkspaceCode",
        parent=styles["Code"],
        fontName="Courier",
        fontSize=8.5,
        leading=11,
        leftIndent=10,
        backColor=colors.HexColor("#F3F4F6"),
    )

    max_img_w = 6.5 * inch
    max_img_h = 4.2 * inch

    story: list = []
    blocks = _parse_markdown_blocks(markdown_text)

    if not blocks or blocks[0].get("type") != "heading":
        story.append(Paragraph(html_escape(title), styles["Title"]))
        story.append(Spacer(1, 8))

    for block in blocks:
        btype = block["type"]
        if btype == "heading":
            level = min(max(int(block["level"]), 1), 3)
            story.append(
                Paragraph(
                    _markdown_inline_to_reportlab_markup(block["text"]),
                    styles[f"Heading{level}"],
                )
            )
            story.append(Spacer(1, 4))
        elif btype == "paragraph":
            story.append(
                Paragraph(
                    _markdown_inline_to_reportlab_markup(block["text"]),
                    body_style,
                )
            )
            story.append(Spacer(1, 6))
        elif btype == "image":
            raw_img = assets.get(block["src"])
            normalized = _normalize_image_for_export(raw_img) if raw_img else None
            if normalized is not None:
                img_bytes, w, h = normalized
                scale = min(max_img_w / float(w), max_img_h / float(h), 1.0)
                rl_img = RLImage(BytesIO(img_bytes), width=w * scale, height=h * scale)
                story.append(rl_img)
                if block["alt"]:
                    story.append(Spacer(1, 3))
                    story.append(Paragraph(html_escape(block["alt"]), caption_style))
                story.append(Spacer(1, 8))
            elif block["alt"]:
                story.append(Paragraph(f"<i>[Image: {html_escape(block['alt'])}]</i>", caption_style))
                story.append(Spacer(1, 6))
        elif btype == "quote":
            story.append(
                Paragraph(
                    _markdown_inline_to_reportlab_markup(block["text"]),
                    quote_style,
                )
            )
            story.append(Spacer(1, 6))
        elif btype == "bullet_list":
            for item in block["items"]:
                story.append(
                    Paragraph(
                        f"&bull; {_markdown_inline_to_reportlab_markup(item)}",
                        ParagraphStyle(
                            "WorkspaceBullet",
                            parent=body_style,
                            leftIndent=14,
                            firstLineIndent=-8,
                        ),
                    )
                )
            story.append(Spacer(1, 6))
        elif btype == "numbered_list":
            for idx, item in enumerate(block["items"], start=1):
                story.append(
                    Paragraph(
                        f"{idx}. {_markdown_inline_to_reportlab_markup(item)}",
                        ParagraphStyle(
                            "WorkspaceNumbered",
                            parent=body_style,
                            leftIndent=16,
                            firstLineIndent=-10,
                        ),
                    )
                )
            story.append(Spacer(1, 6))
        elif btype == "code":
            story.append(Preformatted(block["text"], code_style))
            story.append(Spacer(1, 8))
        elif btype == "table":
            rows = block["rows"]
            col_count = max(len(r) for r in rows)
            table_data = [
                [
                    Paragraph(
                        _markdown_inline_to_reportlab_markup(
                            row[c] if c < len(row) else ""
                        ),
                        body_style,
                    )
                    for c in range(col_count)
                ]
                for row in rows
            ]
            tbl = Table(table_data, repeatRows=1)
            tbl.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E5E7EB")),
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#9CA3AF")),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("LEFTPADDING", (0, 0), (-1, -1), 6),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                        ("TOPPADDING", (0, 0), (-1, -1), 4),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ]
                )
            )
            story.append(tbl)
            story.append(Spacer(1, 8))
        elif btype == "hr":
            story.append(HRFlowable(width="100%", thickness=0.75, color=colors.grey))
            story.append(Spacer(1, 6))

    if not story:
        story.append(Paragraph(html_escape(title), styles["Title"]))

    doc.build(story)
    return buf.getvalue()


class WorkspaceDocumentExporter:
    """Stateless on-demand converter for `.docx`, `.pdf`, and `.md` with embedded image support."""

    def __init__(self, *, max_bytes: int = MAX_EXPORT_BYTES) -> None:
        self.max_bytes = max_bytes

    async def export(
        self,
        *,
        title: str,
        content_text: str,
        fmt: ExportFormat,
        version: int | None = None,
        asset_bytes: dict[str, bytes] | None = None,
    ) -> tuple[bytes, str, str]:
        """Return `(file_bytes, media_type, filename)` without blocking the event loop."""
        normalized_md = normalize_latex_markdown(content_text or "")
        raw_bytes = normalized_md.encode("utf-8")
        if len(raw_bytes) > self.max_bytes:
            raise BadRequestException(
                message=f"Document exceeds maximum export size ({self.max_bytes} bytes).",
                error_code="EXPORT_SIZE_LIMIT_EXCEEDED",
            )

        filename = build_export_filename(title, fmt, version=version)
        if fmt == "md":
            return raw_bytes, "text/markdown; charset=utf-8", filename

        readable_content = latex_math_to_readable(normalized_md)
        if fmt == "docx":
            data = await asyncio.to_thread(
                _render_docx_sync,
                title,
                readable_content,
                asset_bytes,
            )
            return (
                data,
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                filename,
            )
        if fmt == "pdf":
            data = await asyncio.to_thread(
                _render_pdf_sync,
                title,
                readable_content,
                asset_bytes,
            )
            return data, "application/pdf", filename

        raise BadRequestException(
            message=f"Unsupported export format '{fmt}'. Expected docx, pdf, or md.",
            error_code="UNSUPPORTED_EXPORT_FORMAT",
        )


__all__ = [
    "ExportFormat",
    "MAX_EXPORT_BYTES",
    "WorkspaceDocumentExporter",
    "build_export_filename",
]
