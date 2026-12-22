import base64
import hashlib
import io
import re
from pathlib import Path
from types import SimpleNamespace
from typing import get_args, get_origin, get_type_hints
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import duckdb
import openpyxl
import pytest
from openpyxl.chart import BarChart, Reference, ScatterChart, Series
from openpyxl.drawing.image import Image as XLImage
from PIL import Image, ImageDraw

from modules.rag.chunkings.base import BaseChunker
from modules.rag.chunkings.schema import DocumentChunk
from modules.rag.chunkings.tabular_chunker import TabularChunker

BUCKET_SAFE_ASSET_ID_RE = re.compile(r"^[a-z0-9-]+_[a-f0-9]{12}_\d{3}$")


class FakeAsyncOpenAI:
    """Offline async stub for VLM calls during TabularChunker image tests."""

    instances: list["FakeAsyncOpenAI"] = []
    reply_text: str = (
        "Revenue dashboard screenshot showing Q1 pipeline growth across regions."
    )

    def __init__(self, *args, **kwargs):
        self.calls: list[dict] = []
        self.close = AsyncMock(return_value=None)
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=AsyncMock(side_effect=self._create))
        )
        FakeAsyncOpenAI.instances.append(self)

    async def _create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=FakeAsyncOpenAI.reply_text)
                )
            ]
        )


def make_png_stream(width: int, height: int) -> io.BytesIO:
    img = Image.new("RGB", (width, height), color=(240, 248, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([2, 2, width - 3, height - 3], outline=(30, 70, 150), width=2)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf


@pytest.fixture
def stub_vlm(monkeypatch: pytest.MonkeyPatch):
    FakeAsyncOpenAI.instances = []
    FakeAsyncOpenAI.reply_text = (
        "Revenue dashboard screenshot showing Q1 pipeline growth across regions."
    )
    monkeypatch.setattr("modules.rag.chunkings.base.create_llm_client", FakeAsyncOpenAI)
    return FakeAsyncOpenAI


# ---------------------------------------------------------------------------
# Initialization & Contract
# ---------------------------------------------------------------------------


def test_init_inherits_base_and_does_not_check_path_existence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_exists(self):
        raise AssertionError("Path.exists() must not be called in __init__")

    monkeypatch.setattr(Path, "exists", fail_exists)

    chunker = TabularChunker(path="nonexistent/data.xlsx")
    assert isinstance(chunker, BaseChunker)
    assert chunker.path == Path("nonexistent/data.xlsx")
    assert chunker.source == str(Path("nonexistent/data.xlsx"))
    assert chunker.duckdb_path is None
    assert chunker.extract_images is False
    assert chunker.max_tokens == 512
    assert chunker.small_table_row_limit == 25
    assert chunker.table_format == "markdown"


def test_chunk_return_type_annotation_and_document_id_consistency(
    tmp_path: Path,
) -> None:
    ret_hint = get_type_hints(TabularChunker.chunk)["return"]
    assert get_origin(ret_hint) is list
    assert get_args(ret_hint) == (DocumentChunk,)

    csv_path = tmp_path / "metrics.csv"
    csv_path.write_text("name,amount\nAlpha,100\nBeta,200\n", encoding="utf-8")

    chunker = TabularChunker()
    doc_id_1 = uuid4()
    doc_id_2 = uuid4()
    run_1 = chunker.chunk(document_id=doc_id_1, path=csv_path)
    run_2 = chunker.chunk(document_id=doc_id_2, path=csv_path)

    assert len(run_1) == 2  # schema parent + small table child
    assert all(isinstance(c, DocumentChunk) for c in run_1)
    assert all(c.document_id == doc_id_1 for c in run_1)
    assert all(c.document_id == doc_id_2 for c in run_2)
    # Distinct caller document_ids are preserved per chunk() call
    assert run_1[0].document_id != run_2[0].document_id


# ---------------------------------------------------------------------------
# CSV / TSV Happy Paths, Grouping, and DuckDB Persistence
# ---------------------------------------------------------------------------


def test_csv_large_table_grouping_summaries_and_duckdb_persistence(
    tmp_path: Path,
) -> None:
    csv_path = tmp_path / "Sales Report.csv"
    rows = ["region,status,Sales (USD),Sales - USD"]
    for i in range(30):
        reg = "North" if i < 15 else "South"
        st = "Active" if i % 2 == 0 else "Closed"
        rows.append(f"{reg},{st},{100 + i},{50 + i}")
    csv_path.write_text("\n".join(rows), encoding="utf-8")
    expected_hash = hashlib.sha256(csv_path.read_bytes()).hexdigest()

    db_path = tmp_path / "tabular.duckdb"
    chunker = TabularChunker(duckdb_path=db_path, small_table_row_limit=10)
    doc_id = uuid4()
    chunks = chunker.chunk(document_id=doc_id, path=csv_path)

    assert {c.document_id for c in chunks} == {doc_id}
    assert all(c.metadata.content_hash == expected_hash for c in chunks)
    assert all(c.metadata.source == str(csv_path) for c in chunks)

    schema_chunks = [c for c in chunks if c.type == "text"]
    table_chunks = [c for c in chunks if c.type == "table"]
    assert len(schema_chunks) == 1
    assert len(table_chunks) >= 2

    # String grouping and categorical summaries work under pandas 3.x StringDtype
    paths = [c.metadata.path or "" for c in table_chunks]
    assert any("region=North" in p for p in paths)
    assert any("region=South" in p for p in paths)
    assert any("status [" in (c.embed_text or "") for c in table_chunks)

    # Child chunks are linked to parent and chained via prev_id/next_id
    parent_id = schema_chunks[0].id
    assert all(c.metadata.parent_id == parent_id for c in table_chunks)
    assert table_chunks[0].metadata.prev_id is None
    assert table_chunks[-1].metadata.next_id is None
    for i in range(len(table_chunks) - 1):
        assert table_chunks[i].metadata.next_id == table_chunks[i + 1].id
        assert table_chunks[i + 1].metadata.prev_id == table_chunks[i].id

    # DuckDB table persisted with deduplicated slugified columns
    assert schema_chunks[0].asset_metadata is not None
    assert BUCKET_SAFE_ASSET_ID_RE.match(schema_chunks[0].asset_metadata.asset_id)
    assert schema_chunks[0].asset_metadata.asset_key is not None
    assert schema_chunks[0].asset_metadata.asset_key.startswith("duckdb://default#")
    assert str(tmp_path.as_posix()) not in schema_chunks[0].asset_metadata.asset_key

    con = duckdb.connect(str(db_path))
    try:
        tables = [r[0] for r in con.execute("SHOW TABLES").fetchall()]
        assert len(tables) == 1
        cols = [r[0] for r in con.execute(f'DESCRIBE "{tables[0]}"').fetchall()]
        assert "sales_usd" in cols and "sales_usd_1" in cols
    finally:
        con.close()


def test_s3_parquet_backend_uploads_parquet_and_emits_logical_s3_asset_key(
    tmp_path: Path,
    mock_s3_client,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from core.settings import settings

    csv_file = tmp_path / "orders.csv"
    csv_file.write_text("order_id,amount\n1,100.5\n2,250.0\n", encoding="utf-8")
    monkeypatch.setattr(settings, "DUCKDB_BACKEND", "s3_parquet")
    monkeypatch.setattr(settings, "DUCKDB_S3_PARQUET_PREFIX", "rag/tabular")

    chunker = TabularChunker(duckdb_path=tmp_path / "unused.duckdb")
    result = chunker.chunk_with_assets(document_id=uuid4(), path=csv_file)

    assert len(result.tabular_tables) == 1
    table_name = result.tabular_tables[0].duckdb_table_name
    table_chunks = [c for c in result.chunks if c.type == "table"]
    assert table_chunks[0].asset_metadata is not None
    assert table_chunks[0].asset_metadata.asset_key == (
        f"s3://{settings.S3_BUCKET_NAME}/rag/tabular/{table_name}.parquet#{table_name}"
    )
    mock_s3_client.put_object.assert_awaited_once()
    put_kwargs = mock_s3_client.put_object.await_args.kwargs
    assert put_kwargs["Key"] == f"rag/tabular/{table_name}.parquet"
    assert put_kwargs["ContentType"] == "application/vnd.apache.parquet"
    assert put_kwargs["Body"].startswith(b"PAR1")


def test_tsv_and_html_table_format(tmp_path: Path) -> None:
    tsv_path = tmp_path / "data.tsv"
    tsv_path.write_text("col_a\tcol_b\n1\t2\n3\t4\n", encoding="utf-8")

    chunks = TabularChunker(table_format="html").chunk(
        document_id=uuid4(), path=tsv_path, content_hash="explicit-hash-123"
    )

    table_chunks = [c for c in chunks if c.type == "table"]
    assert len(table_chunks) == 1
    assert "<table" in (table_chunks[0].content or "")
    assert all(c.metadata.content_hash == "explicit-hash-123" for c in chunks)


# ---------------------------------------------------------------------------
# Excel Multi-Tab: Blocks, FKs, Native Charts, and Attached Images
# ---------------------------------------------------------------------------


def test_excel_multitab_blocks_fks_charts_and_attached_images(
    tmp_path: Path, stub_vlm
) -> None:
    xlsx_path = tmp_path / "Executive Report.xlsx"
    wb = openpyxl.Workbook()

    ws_cust = wb.active
    assert ws_cust is not None
    ws_cust.title = "Customers"
    ws_cust.append(["customer_id", "customer_name", "tier"])
    ws_cust.append([1, "Acme Corp", "Enterprise"])
    ws_cust.append([2, "Globex", "Starter"])

    ws_ord = wb.create_sheet("Orders")
    # 2-row table (1 header + 1 data row) must be treated as table, not KPI
    ws_ord.append(["customer_id", "amount", "status"])
    ws_ord.append([1.0, 2500.0, "Paid"])

    # Native BarChart + ScatterChart
    bar = BarChart()
    bar.title = "Revenue by Order"
    bar.add_data(Reference(ws_ord, min_col=2, min_row=1, max_row=2), titles_from_data=True)
    bar.set_categories(Reference(ws_ord, min_col=1, min_row=2, max_row=2))
    ws_ord.add_chart(bar, "E2")

    scat = ScatterChart()
    scat.title = "Order Scatter"
    scat.series.append(
        Series(
            Reference(ws_ord, min_col=2, min_row=2, max_row=2),
            Reference(ws_ord, min_col=1, min_row=2, max_row=2),
            title="S1",
        )
    )
    ws_ord.add_chart(scat, "E18")

    # Summary sheet: narrative + merged KPI + meaningful attached image + tiny icon
    ws_sum = wb.create_sheet("Summary")
    ws_sum.merge_cells("A1:D1")
    ws_sum["A1"] = "Executive Quarterly Brief"

    ws_sum.merge_cells("A3:B3")
    ws_sum["A3"] = "Total Revenue"
    ws_sum.merge_cells("A4:B4")
    ws_sum["A4"] = 2500.0
    ws_sum.merge_cells("C3:D3")
    ws_sum["C3"] = "Active Accounts"
    ws_sum.merge_cells("C4:D4")
    ws_sum["C4"] = 2

    ws_sum["B6"] = "Figure 1: Q1 Growth Snapshot"
    ws_sum.add_image(XLImage(make_png_stream(220, 160)), "B7")
    ws_sum.add_image(XLImage(make_png_stream(24, 24)), "F2")  # tiny icon filtered out

    wb.save(xlsx_path)

    # 1. Default extract_images=False skips attached images and makes zero VLM calls
    doc_id_no_img = uuid4()
    chunks_no_img = TabularChunker().chunk(document_id=doc_id_no_img, path=xlsx_path)
    assert all(c.type != "image" for c in chunks_no_img)
    assert stub_vlm.instances == []
    assert {c.document_id for c in chunks_no_img} == {doc_id_no_img}

    # 2. extract_images=True extracts attached image with context & stubbed VLM
    doc_id_with_img = uuid4()
    chunks = TabularChunker(extract_images=True).chunk(
        document_id=doc_id_with_img, path=xlsx_path
    )

    # Every chunk (narrative, KPI, schema, table, chart, image) carries the caller's document_id
    doc_ids = {c.document_id for c in chunks}
    assert doc_ids == {doc_id_with_img}

    # FK join enriched Orders with Acme Corp despite int vs float key types
    ord_tables = [c for c in chunks if c.type == "table" and "Orders" in (c.metadata.path or "")]
    assert len(ord_tables) == 1
    assert "Acme Corp" in (ord_tables[0].content or "")

    # Narrative & KPI detected
    assert any("Executive Quarterly Brief" in (c.content or "") for c in chunks)
    assert any("KPI Summary" in (c.metadata.path or "") for c in chunks)

    # Both native charts extracted
    chart_chunks = [c for c in chunks if " > Chart > " in (c.metadata.path or "")]
    assert len(chart_chunks) == 2
    assert any("Revenue by Order" in (c.content or "") for c in chart_chunks)
    assert any("Order Scatter" in (c.content or "") for c in chart_chunks)

    # Attached image extracted, tiny icon skipped, VLM called once with base64 PNG & context
    image_chunks = [c for c in chunks if c.type == "image"]
    assert len(image_chunks) == 1
    ic = image_chunks[0]
    assert ic.content == stub_vlm.reply_text
    assert "Figure 1: Q1 Growth Snapshot" in (ic.embed_text or "")
    assert ic.asset_metadata is not None
    assert BUCKET_SAFE_ASSET_ID_RE.match(ic.asset_metadata.asset_id)

    assert len(stub_vlm.instances) == 1
    inst = stub_vlm.instances[0]
    assert len(inst.calls) == 1
    inst.close.assert_awaited_once()
    prompt_text = inst.calls[0]["messages"][0]["content"][0]["text"]
    assert "Sheet: Summary" in prompt_text
    assert "Figure 1: Q1 Growth Snapshot" in prompt_text
    img_url = inst.calls[0]["messages"][0]["content"][1]["image_url"]["url"]
    assert img_url.startswith("data:image/png;base64,")
    with Image.open(io.BytesIO(base64.b64decode(img_url.split(",", 1)[1]))) as decoded:
        assert decoded.size == (220, 160)


# ---------------------------------------------------------------------------
# Edge Cases & Sad Paths
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("raw_content", ["", "   \n\t  "])
def test_empty_or_whitespace_csv_returns_empty_list(
    tmp_path: Path, raw_content: str
) -> None:
    p = tmp_path / "empty.csv"
    p.write_text(raw_content, encoding="utf-8")
    assert TabularChunker().chunk(document_id=uuid4(), path=p) == []


def test_long_source_over_500_chars_is_truncated(tmp_path: Path) -> None:
    p = tmp_path / "data.csv"
    p.write_text("a,b\n1,2\n", encoding="utf-8")
    long_source = "https://example.com/files/data.csv?token=" + ("x" * 600)

    chunks = TabularChunker().chunk(document_id=uuid4(), path=p, source=long_source)

    assert len(chunks) > 0
    assert all(len(c.metadata.source) == 500 for c in chunks)
    assert all(c.metadata.source == long_source[:500] for c in chunks)


def test_sad_paths_missing_path_nonexistent_and_unsupported_format(
    tmp_path: Path,
) -> None:
    chunker = TabularChunker()

    with pytest.raises(ValueError, match="Provide a file path"):
        chunker.chunk(document_id=uuid4())

    with pytest.raises(FileNotFoundError):
        chunker.chunk(document_id=uuid4(), path=tmp_path / "does_not_exist.csv")

    bad = tmp_path / "notes.txt"
    bad.write_text("not tabular", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported tabular format"):
        chunker.chunk(document_id=uuid4(), path=bad)


def test_chunk_with_assets_returns_tabular_table_metadata_with_fks_only_when_duckdb_enabled(
    tmp_path: Path,
) -> None:
    xlsx_path = tmp_path / "sales_rel.xlsx"
    wb = openpyxl.Workbook()
    ws_cust = wb.active
    assert ws_cust is not None
    ws_cust.title = "Customers"
    ws_cust.append(["customer_id", "Customer Name"])
    ws_cust.append(["C-1", "Acme Corp"])
    ws_cust.append(["C-2", "Globex Inc"])

    ws_ord = wb.create_sheet("Orders")
    ws_ord.append(["order_id", "customer_id", "Amount"])
    ws_ord.append(["O-1", "C-1", 500])
    ws_ord.append(["O-2", "C-2", 750])
    wb.save(xlsx_path)

    # Without duckdb_path, no DuckDB tables are persisted so tabular_tables is empty
    no_db_result = TabularChunker().chunk_with_assets(
        document_id=uuid4(), path=xlsx_path
    )
    assert no_db_result.tabular_tables == []

    # With duckdb_path, TabularTableMeta captures schema, row/col counts, chunk_id, and FK links
    duckdb_file = tmp_path / "tables.duckdb"
    result = TabularChunker(duckdb_path=duckdb_file).chunk_with_assets(
        document_id=uuid4(), path=xlsx_path
    )

    assert len(result.tabular_tables) == 2
    by_sheet = {t.sheet_name: t for t in result.tabular_tables}
    assert set(by_sheet.keys()) == {"Customers", "Orders"}

    cust_meta = by_sheet["Customers"]
    ord_meta = by_sheet["Orders"]
    chunk_ids = {c.id for c in result.chunks}

    assert cust_meta.chunk_id in chunk_ids
    assert cust_meta.row_count == 2
    assert cust_meta.column_count == 2
    assert [c["name"] for c in cust_meta.columns_schema] == ["customer_id", "customer_name"]
    assert [c["original_name"] for c in cust_meta.columns_schema] == ["customer_id", "Customer Name"]

    assert ord_meta.chunk_id in chunk_ids
    assert ord_meta.row_count == 2
    assert ord_meta.column_count == 3
    assert ord_meta.relationships_meta == {
        "customer_id": {
            "references_table": cust_meta.duckdb_table_name,
            "references_sheet": "Customers",
            "references_column": "customer_id",
        }
    }
