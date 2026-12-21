import asyncio
from io import BytesIO
import re
from typing import Literal
from uuid import UUID

from loguru import logger
import pymupdf
from reportlab.graphics import renderPDF
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.charts.piecharts import Pie
from reportlab.graphics.shapes import Drawing, Rect, String
from reportlab.lib import colors

from core.settings import settings
from database.s3_service import S3StorageService
from modules.coworkspace.repository import CoWorkspaceRepository

COWORK_ASSET_SCHEME = "cowork-asset://"
_COWORK_ASSET_URI_RE = re.compile(
    r"cowork-asset://([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})"
)

_CHART_PALETTE = [
    colors.HexColor("#2563EB"),  # blue
    colors.HexColor("#10B981"),  # emerald
    colors.HexColor("#F59E0B"),  # amber
    colors.HexColor("#EF4444"),  # red
    colors.HexColor("#8B5CF6"),  # violet
    colors.HexColor("#06B6D4"),  # cyan
]


def extract_cowork_asset_ids(markdown_text: str | None) -> list[UUID]:
    """Return unique UUIDs referenced via ``cowork-asset://<uuid>`` in ``markdown_text``."""
    if not markdown_text:
        return []
    ids: list[UUID] = []
    seen: set[UUID] = set()
    for match in _COWORK_ASSET_URI_RE.finditer(markdown_text):
        try:
            uid = UUID(match.group(1))
        except ValueError:
            continue
        if uid not in seen:
            seen.add(uid)
            ids.append(uid)
    return ids


async def hydrate_content_assets(
    *,
    content_text: str,
    owner_user_id: UUID,
    repo: CoWorkspaceRepository,
    s3_service: S3StorageService | None,
) -> tuple[str, dict[str, str]]:
    """Replace ``cowork-asset://<uuid>`` URIs with fresh presigned S3 URLs for editor display."""
    asset_ids = extract_cowork_asset_ids(content_text)
    if not asset_ids or s3_service is None:
        return content_text, {}

    key_map = await repo.get_accessible_image_storage_keys(
        owner_user_id=owner_user_id,
        asset_ids=asset_ids,
    )
    if not key_map:
        return content_text, {}

    async def _sign_one(aid: UUID, storage_key: str) -> tuple[str, str | None]:
        uri = f"{COWORK_ASSET_SCHEME}{aid}"
        try:
            url = await s3_service.generate_download_url(
                object_key=storage_key,
                expires_in=settings.EXPIRES_IN,
            )
            return uri, url
        except Exception as exc:
            logger.warning(
                "CoWorkspace asset signing failed for asset={} ({}: {}).",
                aid,
                type(exc).__name__,
                exc,
            )
            return uri, None

    signed = await asyncio.gather(
        *(_sign_one(aid, key) for aid, (key, _mime) in key_map.items())
    )
    resolved_assets = {uri: url for uri, url in signed if url is not None}
    hydrated = content_text
    for uri, url in resolved_assets.items():
        hydrated = hydrated.replace(uri, url)
    return hydrated, resolved_assets


async def download_content_asset_bytes(
    *,
    content_text: str,
    owner_user_id: UUID,
    repo: CoWorkspaceRepository,
    s3_service: S3StorageService | None,
) -> dict[str, bytes]:
    """Download raw image bytes for every ``cowork-asset://<uuid>`` embedded in ``content_text``."""
    asset_ids = extract_cowork_asset_ids(content_text)
    if not asset_ids or s3_service is None:
        return {}

    key_map = await repo.get_accessible_image_storage_keys(
        owner_user_id=owner_user_id,
        asset_ids=asset_ids,
    )
    if not key_map:
        return {}

    async def _fetch_one(aid: UUID, storage_key: str) -> tuple[str, bytes | None]:
        uri = f"{COWORK_ASSET_SCHEME}{aid}"
        try:
            raw, _ = await s3_service.download_bytes(storage_key)
            return uri, raw if raw else None
        except Exception as exc:
            logger.warning(
                "CoWorkspace asset download failed for export asset={} ({}: {}).",
                aid,
                type(exc).__name__,
                exc,
            )
            return uri, None

    fetched = await asyncio.gather(
        *(_fetch_one(aid, key) for aid, (key, _mime) in key_map.items())
    )
    return {uri: raw for uri, raw in fetched if raw is not None}


def render_chart_png_sync(
    *,
    chart_type: Literal["bar", "line", "pie"],
    title: str,
    labels: list[str],
    series: list[dict],
    width: int = 640,
    height: int = 380,
) -> bytes:
    """Render a crisp publication-grade bar, line, or pie chart to PNG using ReportLab + PyMuPDF.

    Zero external chart dependencies required beyond already-installed ``reportlab`` & ``pymupdf``.
    """
    cleaned_labels = [str(lb)[:24] for lb in labels[:24]]
    if not cleaned_labels or not series:
        raise ValueError("labels and series must be non-empty to render a chart.")

    drawing = Drawing(width, height)
    # Clean white card background
    drawing.add(
        Rect(
            0,
            0,
            width,
            height,
            fillColor=colors.white,
            strokeColor=colors.HexColor("#E5E7EB"),
            strokeWidth=1,
        )
    )
    # Chart title
    drawing.add(
        String(
            width / 2,
            height - 28,
            (title or "Chart")[:70],
            textAnchor="middle",
            fontName="Helvetica-Bold",
            fontSize=13,
            fillColor=colors.HexColor("#111827"),
        )
    )

    if chart_type == "pie":
        first_vals = [max(0.0, float(v)) for v in (series[0].get("values") or [])[: len(cleaned_labels)]]
        if not first_vals or sum(first_vals) <= 0:
            raise ValueError("Pie chart requires positive numeric values.")
        pie = Pie()
        pie.x = int(width * 0.28)
        pie.y = 55
        pie.width = min(240, int(height * 0.62))
        pie.height = pie.width
        pie.data = first_vals
        pie.labels = cleaned_labels[: len(first_vals)]
        pie.sideLabels = True
        for idx in range(len(first_vals)):
            pie.slices[idx].fillColor = _CHART_PALETTE[idx % len(_CHART_PALETTE)]
            pie.slices[idx].strokeColor = colors.white
            pie.slices[idx].strokeWidth = 1
        drawing.add(pie)

    elif chart_type == "line":
        lp = LinePlot()
        lp.x = 65
        lp.y = 65
        lp.width = width - 110
        lp.height = height - 125
        plot_data = []
        for s_idx, s in enumerate(series[: len(_CHART_PALETTE)]):
            vals = [float(v) for v in (s.get("values") or [])[: len(cleaned_labels)]]
            if vals:
                plot_data.append([(i, vals[i]) for i in range(len(vals))])
                lp.lines[s_idx].strokeColor = _CHART_PALETTE[s_idx % len(_CHART_PALETTE)]
                lp.lines[s_idx].strokeWidth = 2.2
        if not plot_data:
            raise ValueError("Line chart requires numeric series values.")
        lp.data = plot_data
        lp.xValueAxis.valueMin = 0
        lp.xValueAxis.valueMax = max(1, len(cleaned_labels) - 1)
        lp.xValueAxis.valueStep = max(1, len(cleaned_labels) // 8)
        lp.xValueAxis.labelTextFormat = lambda v: (
            cleaned_labels[int(round(v))]
            if 0 <= int(round(v)) < len(cleaned_labels)
            else ""
        )
        lp.yValueAxis.strokeColor = colors.HexColor("#9CA3AF")
        lp.xValueAxis.strokeColor = colors.HexColor("#9CA3AF")
        drawing.add(lp)

    else:
        bc = VerticalBarChart()
        bc.x = 65
        bc.y = 65
        bc.width = width - 110
        bc.height = height - 125
        data_rows: list[list[float]] = []
        for s_idx, s in enumerate(series[: len(_CHART_PALETTE)]):
            vals = [float(v) for v in (s.get("values") or [])[: len(cleaned_labels)]]
            if vals:
                padded = vals + [0.0] * max(0, len(cleaned_labels) - len(vals))
                data_rows.append(padded)
                bc.bars[s_idx].fillColor = _CHART_PALETTE[s_idx % len(_CHART_PALETTE)]
                bc.bars[s_idx].strokeColor = colors.white
        if not data_rows:
            raise ValueError("Bar chart requires numeric series values.")
        bc.data = data_rows
        bc.categoryAxis.categoryNames = cleaned_labels
        bc.categoryAxis.labels.boxAnchor = "ne"
        bc.categoryAxis.labels.angle = 30 if len(cleaned_labels) > 6 else 0
        bc.categoryAxis.labels.fontSize = 8
        bc.valueAxis.valueMin = min(0.0, min(v for row in data_rows for v in row))
        bc.valueAxis.strokeColor = colors.HexColor("#9CA3AF")
        bc.categoryAxis.strokeColor = colors.HexColor("#9CA3AF")
        drawing.add(bc)

    # Compact legend strip at bottom when multiple named series exist
    named_series = [str(s.get("name") or f"Series {i+1}")[:22] for i, s in enumerate(series[: len(_CHART_PALETTE)])]
    if chart_type != "pie" and len(named_series) > 1:
        x_cursor = 65
        for idx, s_name in enumerate(named_series):
            drawing.add(
                Rect(
                    x_cursor,
                    14,
                    10,
                    10,
                    fillColor=_CHART_PALETTE[idx % len(_CHART_PALETTE)],
                    strokeWidth=0,
                )
            )
            drawing.add(
                String(
                    x_cursor + 14,
                    15,
                    s_name,
                    fontName="Helvetica",
                    fontSize=8.5,
                    fillColor=colors.HexColor("#374151"),
                )
            )
            x_cursor += 110

    pdf_bytes = renderPDF.drawToString(drawing)
    pdf_doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        page = pdf_doc[0]
        pix = page.get_pixmap(matrix=pymupdf.Matrix(2.0, 2.0), alpha=False)
        return pix.tobytes("png")
    finally:
        pdf_doc.close()


async def render_chart_png(
    *,
    chart_type: Literal["bar", "line", "pie"],
    title: str,
    labels: list[str],
    series: list[dict],
) -> bytes:
    """Async non-blocking wrapper for chart PNG rendering."""
    return await asyncio.to_thread(
        render_chart_png_sync,
        chart_type=chart_type,
        title=title,
        labels=labels,
        series=series,
    )
