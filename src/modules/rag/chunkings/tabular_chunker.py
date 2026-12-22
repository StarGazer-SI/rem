import csv
import hashlib
from loguru import logger
import re
import shutil
import subprocess
import tempfile
from collections import deque
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any, Literal
from uuid import UUID

import duckdb
import openpyxl
from openpyxl.utils import range_boundaries
import pandas as pd
from openpyxl.chartsheet.chartsheet import Chartsheet
from openpyxl.worksheet.worksheet import Worksheet
from PIL import Image, UnidentifiedImageError

from clients.duckdb_client import duckdb_client, duckdb_write_cursor
from core.runtime_config import get_runtime_config
from core.settings import settings
from database.s3_service import S3StorageService
from modules.rag.chunkings.base import BaseChunker, ImageTask
from modules.rag.chunkings.schema import (
    AssetMetadata,
    ChunkResult,
    DocumentChunk,
    DocumentMetadata,
    TabularTableMeta,
)
from utils.tokenizer import get_tokenizer


@dataclass
class DetectedBlock:
    sheet_name: str
    sheet_idx: int
    block_idx: int
    bbox: list[int]  # 1-based Excel coords: [min_col, min_row, max_col, max_row]
    kind: Literal["narrative", "kpi", "table"]
    title: str | None = None
    df: pd.DataFrame | None = None
    text_lines: list[str] = field(default_factory=list)
    table_name: str = ""


@dataclass
class _PersistedDuckDBTable:
    asset_key: str
    sql_table: str
    columns_schema: list[dict[str, Any]]
    col_name_map: dict[str, str]


class TabularChunker(BaseChunker):
    """Schema-aware chunker for multi-tab Excel (.xlsx/.xlsm) and CSV/TSV files."""

    def __init__(
        self,
        path: Path | str | None = None,
        source: str | None = None,
        max_tokens: int | None = None,
        small_table_row_limit: int | None = None,
        table_format: Literal["markdown", "html"] = "markdown",
        recalc_formulas: bool = True,
        resolve_foreign_keys: bool = True,
        extract_images: bool = False,
        duckdb_path: Path | str | None = None,
        tokenizer_encoding: str | None = None,
    ):
        super().__init__(path=path, source=source)
        c_cfg = get_runtime_config().rag_chunking
        self.max_tokens = max_tokens if max_tokens is not None else c_cfg.tabular_max_tokens
        self.small_table_row_limit = (
            small_table_row_limit
            if small_table_row_limit is not None
            else c_cfg.tabular_small_table_row_limit
        )
        self.table_format = table_format
        self.recalc_formulas = recalc_formulas
        self.resolve_foreign_keys = resolve_foreign_keys
        self.extract_images = extract_images
        self.duckdb_path: Path | None = Path(duckdb_path) if duckdb_path else None
        self._tokenizer_encoding = tokenizer_encoding
        self._tokenizer_instance: Any | None = None

    @property
    def _enc(self) -> Any:
        if self._tokenizer_instance is None:
            self._tokenizer_instance = get_tokenizer(self._tokenizer_encoding)
        return self._tokenizer_instance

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
        target_raw = path if path is not None else self.path
        if target_raw is None:
            raise ValueError("Provide a file path.")
        target = Path(target_raw)

        resolved_source = (
            source
            if source is not None
            else (
                self.source
                if path is None and self.source is not None
                else str(target)
            )
        )
        doc_source = resolved_source[:500]
        file_hash = content_hash if content_hash is not None else self._file_sha256(target)
        source_slug = self._slugify(self.extract_source_stem(doc_source), fallback="doc")

        suffix = target.suffix.lower()
        chart_chunks: list[DocumentChunk] = []
        image_tasks: list[ImageTask] = []
        if suffix in (".csv", ".tsv"):
            blocks = self._load_csv_blocks(target)
        elif suffix in (".xlsx", ".xlsm"):
            blocks, chart_chunks, image_tasks = self._load_excel_blocks(
                file_path=target,
                doc_source=doc_source,
                file_hash=file_hash,
                document_id=document_id,
            )
        else:
            raise ValueError(f"Unsupported tabular format: {suffix}")

        table_blocks = [
            b for b in blocks if b.kind == "table" and b.df is not None and not b.df.empty
        ]
        rels = self._detect_relationships(table_blocks) if self.resolve_foreign_keys else {}

        # Persist clean raw tables to DuckDB for Layer 2 computational queries (MCP tool)
        persisted_tables: dict[str, _PersistedDuckDBTable] = {}
        if self.duckdb_path is not None and table_blocks:
            persisted_tables = self._persist_to_duckdb(
                source_slug=source_slug,
                file_hash=file_hash,
                table_blocks=table_blocks,
            )

        chunks: list[DocumentChunk] = []
        tabular_tables: list[TabularTableMeta] = []
        asset_counter = 0

        for blk in blocks:
            base_path = (
                blk.sheet_name
                if not blk.title or blk.title == blk.sheet_name
                else f"{blk.sheet_name} > {blk.title}"
            )

            # Narrative banners & KPI strips
            if blk.kind in ("narrative", "kpi"):
                text = "\n".join(blk.text_lines)
                if not text.strip():
                    continue
                cid = self._require_uuid(
                    f"{doc_source}:{blk.sheet_name}:block:{blk.block_idx}"
                )
                chunks.append(
                    DocumentChunk(
                        document_id=document_id,
                        id=cid,
                        type="text",
                        embed_text=f"{base_path}\n{text}",
                        content=text,
                        metadata=DocumentMetadata(
                            source=doc_source,
                            page=blk.sheet_idx,
                            path=base_path,
                            content_hash=file_hash,
                        ),
                    )
                )
                continue

            if blk.df is None or blk.df.empty:
                continue

            asset_counter += 1
            asset_id = self.build_asset_id(
                source=doc_source,
                content_hash=file_hash,
                asset_counter=asset_counter,
            )
            persisted_info = persisted_tables.get(blk.table_name)
            asset_key = persisted_info.asset_key if persisted_info is not None else None
            df = blk.df.copy()
            fks = rels.get(blk.table_name, {})

            # Level 0: Table Schema Profile Chunk (Parent)
            profile_text = self._profile_table(blk, df, fks, asset_key=asset_key)
            sample_table = self._format_df(df.head(3))
            parent_id = self._require_uuid(
                f"{doc_source}:{blk.sheet_name}:schema:{blk.block_idx}"
            )
            chunks.append(
                DocumentChunk(
                    document_id=document_id,
                    id=parent_id,
                    type="text",
                    embed_text=f"{base_path} > Schema\n{profile_text}",
                    content=f"{profile_text}\n\nSample Rows:\n{sample_table}",
                    metadata=DocumentMetadata(
                        source=doc_source,
                        page=blk.sheet_idx,
                        path=f"{base_path} > Schema",
                        content_hash=file_hash,
                    ),
                    asset_metadata=AssetMetadata(
                        bbox=blk.bbox,
                        asset_id=asset_id,
                        asset_key=asset_key,
                    ),
                )
            )

            if persisted_info is not None:
                relationships_meta: dict[str, Any] = {}
                for fk_col, (parent_blk, pk_col) in fks.items():
                    fk_sql_col = persisted_info.col_name_map.get(fk_col, fk_col)
                    parent_info = persisted_tables.get(parent_blk.table_name)
                    ref_table = (
                        parent_info.sql_table
                        if parent_info is not None
                        else parent_blk.table_name
                    )
                    ref_col = (
                        parent_info.col_name_map.get(pk_col, pk_col)
                        if parent_info is not None
                        else pk_col
                    )
                    relationships_meta[fk_sql_col] = {
                        "references_table": ref_table,
                        "references_sheet": parent_blk.sheet_name,
                        "references_column": ref_col,
                    }

                tabular_tables.append(
                    TabularTableMeta(
                        chunk_id=parent_id,
                        sheet_name=blk.sheet_name[:255] if blk.sheet_name else None,
                        table_title=blk.title[:255] if blk.title else None,
                        duckdb_table_name=persisted_info.sql_table,
                        row_count=len(df),
                        column_count=len(df.columns),
                        columns_schema=persisted_info.columns_schema,
                        relationships_meta=relationships_meta,
                    )
                )

            # Enrich child rows with parent display attributes via FK left-joins
            enriched_df = self._enrich_with_fks(df, fks)

            # Level 1: Adaptive child chunks (whole small table OR schema-aware entity/period groups)
            child_chunks = self._emit_table_children(
                document_id=document_id,
                blk=blk,
                enriched_df=enriched_df,
                fks=fks,
                base_path=base_path,
                doc_source=doc_source,
                file_hash=file_hash,
                parent_id=parent_id,
                asset_id=asset_id,
                asset_key=asset_key,
            )
            chunks.extend(child_chunks)

        # Assign sequential bucket-safe asset IDs to native Excel chart chunks
        for chart_chunk in chart_chunks:
            asset_counter += 1
            if chart_chunk.asset_metadata is not None:
                chart_chunk.asset_metadata.asset_id = self.build_asset_id(
                    source=doc_source,
                    content_hash=file_hash,
                    asset_counter=asset_counter,
                )
            chunks.append(chart_chunk)

        # Assign sequential bucket-safe asset IDs to attached Excel images & enrich via VLM
        image_pairs: list[tuple[DocumentChunk, Image.Image]] = []
        if self.extract_images and image_tasks:
            for task in image_tasks:
                asset_counter += 1
                if task.chunk.asset_metadata is not None:
                    task.chunk.asset_metadata.asset_id = self.build_asset_id(
                        source=doc_source,
                        content_hash=file_hash,
                        asset_counter=asset_counter,
                    )
            image_pairs = self.run_async(
                self.describe_image_chunks(image_tasks, image_from_pdf=False)
            )
            chunks.extend(img_chunk for img_chunk, _ in image_pairs)

        return ChunkResult(
            chunks=chunks,
            image_assets=image_pairs,
            tabular_tables=tabular_tables,
        )

    # ------------------------------------------------------------------
    # Shared Helpers
    # ------------------------------------------------------------------
    def _slugify(self, value: str, fallback: str = "table") -> str:
        slug = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip().lower()).strip("_")
        return slug or fallback

    def _require_uuid(self, raw_id: str) -> UUID:
        uid = self.to_uuid(raw_id)
        assert uid is not None
        return uid

    def _is_text_series(self, series: pd.Series) -> bool:
        return bool(pd.api.types.is_string_dtype(series) or series.dtype == object)

    def _normalize_join_key(self, series: pd.Series) -> pd.Series:
        """Normalize FK/PK values to consistent strings so int/float/str joins align."""
        def _fmt(val: Any) -> str | None:
            if pd.isna(val):
                return None
            if isinstance(val, float) and val.is_integer():
                return str(int(val))
            return str(val).strip()

        return series.map(_fmt)

    # ------------------------------------------------------------------
    # Stage 1: Ingestion & Formula Recalculation Gate
    # ------------------------------------------------------------------
    def _file_sha256(self, file_path: Path) -> str:
        h = hashlib.sha256()
        with file_path.open("rb") as f:
            for block in iter(lambda: f.read(65536), b""):
                h.update(block)
        return h.hexdigest()

    def _has_uncached_formulas(
        self,
        wb_raw: openpyxl.Workbook,
        wb_val: openpyxl.Workbook,
    ) -> bool:
        for name in wb_raw.sheetnames:
            ws_raw = wb_raw[name]
            ws_val = wb_val[name]
            if not isinstance(ws_raw, Worksheet) or not isinstance(ws_val, Worksheet):
                continue
            for row_f, row_v in zip(
                ws_raw.iter_rows(values_only=True),
                ws_val.iter_rows(values_only=True),
            ):
                for vf, vv in zip(row_f, row_v):
                    if isinstance(vf, str) and vf.startswith("=") and vv is None:
                        return True
        return False

    def _recalc_with_libreoffice(self, file_path: Path, tmp_dir: Path) -> Path:
        soffice = shutil.which("soffice") or shutil.which("libreoffice")
        if not soffice:
            logger.warning("Uncached formulas detected, but LibreOffice is not installed.")
            return file_path
        try:
            subprocess.run(
                [
                    soffice,
                    "--headless",
                    "--convert-to",
                    "xlsx",
                    "--outdir",
                    str(tmp_dir),
                    str(file_path),
                ],
                check=True,
                timeout=60,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except subprocess.SubprocessError as exc:
            logger.warning("LibreOffice formula recalculation failed (%s); using original file.", exc)
            return file_path

        converted = tmp_dir / f"{file_path.stem}.xlsx"
        return converted if converted.exists() else file_path

    def _load_csv_blocks(self, file_path: Path) -> list[DetectedBlock]:
        raw_bytes = file_path.read_bytes()
        if not raw_bytes.strip():
            return []

        raw_sample = raw_bytes[:8192].decode("utf-8", errors="replace")
        try:
            dialect = csv.Sniffer().sniff(raw_sample, delimiters=",;\t|")
            sep = dialect.delimiter
        except csv.Error:
            sep = "\t" if file_path.suffix.lower() == ".tsv" else ","

        try:
            df = pd.read_csv(file_path, sep=sep, encoding_errors="replace")
        except pd.errors.EmptyDataError:
            return []

        if df.empty:
            return []

        tname = self._slugify(file_path.stem)
        return [
            DetectedBlock(
                sheet_name=file_path.stem,
                sheet_idx=1,
                block_idx=1,
                bbox=[1, 1, len(df.columns), len(df) + 1],
                kind="table",
                title=file_path.stem,
                df=df,
                table_name=tname,
            )
        ]

    # ------------------------------------------------------------------
    # Stage 2: Sheet Layout Analysis, Unmerging & Island Detection
    # ------------------------------------------------------------------
    def _load_excel_blocks(
        self,
        file_path: Path,
        doc_source: str,
        file_hash: str,
        document_id: UUID,
    ) -> tuple[list[DetectedBlock], list[DocumentChunk], list[ImageTask]]:
        with tempfile.TemporaryDirectory() as tmp_dir:
            wb_val = openpyxl.load_workbook(file_path, data_only=True)
            wb_raw = openpyxl.load_workbook(file_path, data_only=False)

            try:
                if self.recalc_formulas and self._has_uncached_formulas(wb_raw, wb_val):
                    recalc_path = self._recalc_with_libreoffice(file_path, Path(tmp_dir))
                    if recalc_path != file_path:
                        wb_val.close()
                        wb_raw.close()
                        wb_val = openpyxl.load_workbook(recalc_path, data_only=True)
                        wb_raw = openpyxl.load_workbook(recalc_path, data_only=False)

                blocks: list[DetectedBlock] = []
                chart_chunks: list[DocumentChunk] = []
                image_tasks: list[ImageTask] = []
                seen_table_names: dict[str, int] = {}

                for s_idx, s_name in enumerate(wb_val.sheetnames, start=1):
                    ws_val = wb_val[s_name]
                    ws_raw = wb_raw[s_name]

                    # Extract native charts from both regular worksheets and standalone chartsheets
                    if isinstance(ws_val, (Worksheet, Chartsheet)):
                        chart_chunks.extend(
                            self._extract_chart_chunks(
                                ws=ws_val,
                                wb_val=wb_val,
                                sheet_name=s_name,
                                sheet_idx=s_idx,
                                doc_source=doc_source,
                                file_hash=file_hash,
                                document_id=document_id,
                            )
                        )

                    if not isinstance(ws_val, Worksheet) or not isinstance(ws_raw, Worksheet):
                        continue

                    grid, merged = self._extract_grid_with_unmerge(ws_val)

                    # Fallback to raw formula string only if cached value is missing
                    grid_raw, _ = self._extract_grid_with_unmerge(ws_raw)
                    for coord, raw_v in grid_raw.items():
                        if coord not in grid:
                            grid[coord] = raw_v

                    sheet_blocks: list[DetectedBlock] = []
                    for b_idx, bounds in enumerate(self._find_islands(grid), start=1):
                        blk = self._parse_island(
                            sheet_name=s_name,
                            sheet_idx=s_idx,
                            block_idx=b_idx,
                            bounds=bounds,
                            grid=grid,
                            merged_ranges=merged,
                        )
                        if blk.kind == "table" and blk.table_name:
                            count = seen_table_names.get(blk.table_name, 0)
                            seen_table_names[blk.table_name] = count + 1
                            if count > 0:
                                blk.table_name = f"{blk.table_name}_{count + 1}"
                        sheet_blocks.append(blk)
                        blocks.append(blk)

                    # Extract attached images while the workbook zip stream is still open
                    if self.extract_images:
                        image_tasks.extend(
                            self._extract_image_tasks(
                                ws=ws_val,
                                sheet_name=s_name,
                                sheet_idx=s_idx,
                                doc_source=doc_source,
                                file_hash=file_hash,
                                document_id=document_id,
                                grid=grid,
                                sheet_blocks=sheet_blocks,
                            )
                        )

                return blocks, chart_chunks, image_tasks
            finally:
                wb_val.close()
                wb_raw.close()

    def _extract_grid_with_unmerge(
        self, ws: Worksheet
    ) -> tuple[dict[tuple[int, int], Any], list[tuple[int, int, int, int]]]:
        merged_ranges: list[tuple[int, int, int, int]] = [
            (rng.min_row, rng.min_col, rng.max_row, rng.max_col)
            for rng in ws.merged_cells.ranges
        ]
        grid: dict[tuple[int, int], Any] = {}
        for row in ws.iter_rows():
            for cell in row:
                if (
                    cell.row is not None
                    and cell.column is not None
                    and cell.value is not None
                    and str(cell.value).strip() != ""
                ):
                    grid[(cell.row, cell.column)] = cell.value

        # Propagate merged top-left values so island flood-fill sees full spans
        for min_r, min_c, max_r, max_c in merged_ranges:
            top_left = grid.get((min_r, min_c))
            if top_left is not None:
                for r in range(min_r, max_r + 1):
                    for c in range(min_c, max_c + 1):
                        grid[(r, c)] = top_left
        return grid, merged_ranges

    def _find_islands(
        self, grid: dict[tuple[int, int], Any]
    ) -> list[tuple[int, int, int, int]]:
        visited: set[tuple[int, int]] = set()
        islands: list[tuple[int, int, int, int]] = []
        for coord in sorted(grid.keys()):
            if coord in visited:
                continue
            q = deque([coord])
            visited.add(coord)
            min_r = max_r = coord[0]
            min_c = max_c = coord[1]
            while q:
                r, c = q.popleft()
                min_r, max_r = min(min_r, r), max(max_r, r)
                min_c, max_c = min(min_c, c), max(max_c, c)
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nxt = (r + dr, c + dc)
                    if nxt in grid and nxt not in visited:
                        visited.add(nxt)
                        q.append(nxt)
            islands.append((min_r, min_c, max_r, max_c))
        return sorted(islands, key=lambda b: (b[0], b[1]))

    def _parse_island(
        self,
        sheet_name: str,
        sheet_idx: int,
        block_idx: int,
        bounds: tuple[int, int, int, int],
        grid: dict[tuple[int, int], Any],
        merged_ranges: list[tuple[int, int, int, int]],
    ) -> DetectedBlock:
        min_r, min_c, max_r, max_c = bounds
        bbox = [min_c, min_r, max_c, max_r]
        n_rows = max_r - min_r + 1
        n_cols = max_c - min_c + 1

        def row_unique_cells(r: int) -> list[Any]:
            vals: list[Any] = []
            seen_merges: set[tuple[int, int, int, int]] = set()
            for c in range(min_c, max_c + 1):
                merge_hit = next(
                    (
                        mr
                        for mr in merged_ranges
                        if mr[0] <= r <= mr[2] and mr[1] <= c <= mr[3]
                    ),
                    None,
                )
                if merge_hit is not None:
                    if merge_hit in seen_merges:
                        continue
                    seen_merges.add(merge_hit)
                v = grid.get((r, c))
                if v is not None and str(v).strip() != "":
                    vals.append(v)
            return vals

        rows_unique: dict[int, list[Any]] = {
            r: row_unique_cells(r) for r in range(min_r, max_r + 1)
        }

        # 1. Single-column narrative / banner
        row_counts = [len(vals) for vals in rows_unique.values()]
        if n_cols == 1 or max(row_counts) <= 1:
            lines = [
                str(vals[0]).strip()
                for vals in rows_unique.values()
                if vals
            ]
            return DetectedBlock(
                sheet_name=sheet_name,
                sheet_idx=sheet_idx,
                block_idx=block_idx,
                bbox=bbox,
                kind="narrative",
                title=lines[0] if lines else None,
                text_lines=lines,
            )

        # 2. Two-row KPI card strip (requires horizontal merged label cells so
        #    normal 1-row data tables are not misclassified as KPI strips)
        if n_rows == 2:
            has_kpi_merges = any(
                mr[0] == min_r and mr[3] > mr[1] and mr[1] >= min_c and mr[3] <= max_c
                for mr in merged_ranges
            )
            r1_vals = rows_unique[min_r]
            r2_vals = rows_unique[min_r + 1]
            if (
                has_kpi_merges
                and len(r1_vals) == len(r2_vals)
                and all(isinstance(v, str) for v in r1_vals)
            ):
                lines = [
                    f"{k}: {v:,.2f}" if isinstance(v, float) else f"{k}: {v}"
                    for k, v in zip(r1_vals, r2_vals)
                ]
                return DetectedBlock(
                    sheet_name=sheet_name,
                    sheet_idx=sheet_idx,
                    block_idx=block_idx,
                    bbox=bbox,
                    kind="kpi",
                    title="KPI Summary",
                    text_lines=lines,
                )

        # 3. Table block: peel off leading single-cell title rows (e.g., B8 above B9:E14)
        title_lines: list[str] = []
        header_start_r = min_r
        while header_start_r < max_r and len(rows_unique[header_start_r]) == 1:
            title_lines.append(str(rows_unique[header_start_r][0]).strip())
            header_start_r += 1

        # Detect 2-row hierarchical merged header (e.g., "Q1 2026" spanning "Actual | Budget")
        has_horiz_header_merge = any(
            mr[0] == header_start_r and mr[3] > mr[1] and mr[1] >= min_c and mr[3] <= max_c
            for mr in merged_ranges
        )
        next_row_vals = [grid.get((header_start_r + 1, c)) for c in range(min_c, max_c + 1)]
        use_two_row_header = (
            has_horiz_header_merge
            and header_start_r + 1 < max_r
            and any(v is not None for v in next_row_vals)
            and all(isinstance(v, str) for v in next_row_vals if v is not None)
        )

        raw_headers: list[str] = []
        for c in range(min_c, max_c + 1):
            top = grid.get((header_start_r, c))
            if use_two_row_header:
                sub = grid.get((header_start_r + 1, c))
                if top and sub and str(top).strip() != str(sub).strip():
                    raw_headers.append(f"{str(top).strip()} - {str(sub).strip()}")
                else:
                    raw_headers.append(str(sub or top or f"col_{c - min_c + 1}").strip())
            else:
                raw_headers.append(
                    str(top).strip() if top is not None else f"col_{c - min_c + 1}"
                )

        data_start_r = header_start_r + (2 if use_two_row_header else 1)

        # Deduplicate column names
        seen_cols: dict[str, int] = {}
        headers: list[str] = []
        for h in raw_headers:
            clean_h = h or "unnamed"
            if clean_h in seen_cols:
                seen_cols[clean_h] += 1
                headers.append(f"{clean_h}_{seen_cols[clean_h]}")
            else:
                seen_cols[clean_h] = 0
                headers.append(clean_h)

        rows: list[list[Any]] = []
        for r in range(data_start_r, max_r + 1):
            vals = [grid.get((r, c), None) for c in range(min_c, max_c + 1)]
            if any(v is not None and str(v).strip() != "" for v in vals):
                rows.append(vals)

        df = pd.DataFrame(rows, columns=headers)
        block_title = " - ".join(title_lines) if title_lines else sheet_name
        tname = self._slugify(f"{sheet_name}_{block_title}" if title_lines else sheet_name)
        return DetectedBlock(
            sheet_name=sheet_name,
            sheet_idx=sheet_idx,
            block_idx=block_idx,
            bbox=[min_c, header_start_r, max_c, max_r],
            kind="table",
            title=block_title,
            df=df,
            table_name=tname,
        )

    # ------------------------------------------------------------------
    # Stage 3: Schema Profiling, PK/FK Detection & DuckDB Persistence
    # ------------------------------------------------------------------
    def _detect_relationships(
        self, table_blocks: list[DetectedBlock]
    ) -> dict[str, dict[str, tuple[DetectedBlock, str]]]:
        sheet_tables: dict[str, DetectedBlock] = {}
        for blk in table_blocks:
            if blk.df is not None and blk.sheet_name.lower() != "schema_metadata":
                sheet_tables.setdefault(blk.sheet_name.lower(), blk)

        rels: dict[str, dict[str, tuple[DetectedBlock, str]]] = {}

        # 1. Explicit Schema_Metadata tab if present
        meta_blk = next(
            (
                b
                for b in table_blocks
                if b.sheet_name.lower() == "schema_metadata" and b.df is not None
            ),
            None,
        )
        if meta_blk is not None and meta_blk.df is not None:
            meta_df = meta_blk.df
            cols_lower = {str(c).lower(): c for c in meta_df.columns}
            if {"table_name", "column_name", "key_type", "references"}.issubset(cols_lower):
                for _, row in meta_df.iterrows():
                    if str(row[cols_lower["key_type"]]).strip().upper() == "FK":
                        child_sheet = str(row[cols_lower["table_name"]]).strip().lower()
                        fk_col = str(row[cols_lower["column_name"]]).strip()
                        ref = str(row[cols_lower["references"]]).strip()
                        if "." in ref and child_sheet in sheet_tables:
                            parent_sheet, pk_col = ref.split(".", 1)
                            pk_col = pk_col.strip()
                            parent_blk = sheet_tables.get(parent_sheet.strip().lower())
                            child_blk = sheet_tables[child_sheet]
                            if (
                                parent_blk is not None
                                and parent_blk.df is not None
                                and child_blk.df is not None
                                and pk_col in parent_blk.df.columns
                                and fk_col in child_blk.df.columns
                            ):
                                rels.setdefault(child_blk.table_name, {})[fk_col] = (
                                    parent_blk,
                                    pk_col,
                                )

        # 2. Heuristic PK/FK inference for workbooks without a metadata tab
        pk_candidates: list[tuple[DetectedBlock, str, set[str]]] = []
        for blk in table_blocks:
            if blk.df is None or blk.sheet_name.lower() == "schema_metadata" or blk.df.empty:
                continue
            for col in blk.df.columns:
                col_str = str(col)
                if col_str.lower().endswith("_id") or col_str.lower() == "id":
                    norm = self._normalize_join_key(blk.df[col]).dropna()
                    if len(norm) > 0 and norm.nunique() == len(norm):
                        pk_candidates.append((blk, col_str, set(norm.tolist())))

        for child_blk in table_blocks:
            if (
                child_blk.df is None
                or child_blk.sheet_name.lower() == "schema_metadata"
                or child_blk.df.empty
            ):
                continue
            for col in child_blk.df.columns:
                col_str = str(col)
                if col_str in rels.get(child_blk.table_name, {}):
                    continue
                if not (col_str.lower().endswith("_id") or col_str.lower() == "id"):
                    continue
                child_vals = set(self._normalize_join_key(child_blk.df[col]).dropna().tolist())
                if not child_vals:
                    continue
                for parent_blk, pk_col, parent_vals in pk_candidates:
                    if parent_blk.table_name == child_blk.table_name:
                        continue
                    if pk_col.lower() == col_str.lower():
                        if len(child_vals & parent_vals) / len(child_vals) >= 0.8:
                            rels.setdefault(child_blk.table_name, {})[col_str] = (
                                parent_blk,
                                pk_col,
                            )
                            break
        return rels

    def _persist_to_duckdb(
        self,
        source_slug: str,
        file_hash: str,
        table_blocks: list[DetectedBlock],
    ) -> dict[str, _PersistedDuckDBTable]:
        if self.duckdb_path is None:
            return {}

        short_hash = re.sub(r"[^a-z0-9]", "", file_hash.lower())[:12]
        persisted: dict[str, _PersistedDuckDBTable] = {}
        prepared_tables: list[
            tuple[DetectedBlock, str, pd.DataFrame, list[dict[str, Any]], dict[str, str]]
        ] = []

        for blk in table_blocks:
            if blk.df is None or blk.df.empty:
                continue

            base_name = (
                source_slug
                if blk.table_name == source_slug
                else f"{source_slug}__{blk.table_name}"
            )
            if short_hash:
                sql_table = f"{base_name[:240]}__{short_hash}"
            else:
                sql_table = base_name[:255]

            clean_df = blk.df.copy()
            orig_cols = [str(c) for c in clean_df.columns]
            # Deduplicate columns after slugifying so DuckDB never sees duplicate names
            seen_sql_cols: dict[str, int] = {}
            sql_cols: list[str] = []
            for c in orig_cols:
                col_slug = self._slugify(c, fallback="col")
                if col_slug in seen_sql_cols:
                    seen_sql_cols[col_slug] += 1
                    sql_cols.append(f"{col_slug}_{seen_sql_cols[col_slug]}")
                else:
                    seen_sql_cols[col_slug] = 0
                    sql_cols.append(col_slug)
            clean_df.columns = sql_cols

            col_name_map = dict(zip(orig_cols, sql_cols))
            columns_schema = [
                {
                    "name": col_slug,
                    "original_name": orig_col,
                    "dtype": str(clean_df[col_slug].dtype),
                    "nullable": bool(clean_df[col_slug].isna().any()),
                }
                for orig_col, col_slug in zip(orig_cols, sql_cols)
            ]
            prepared_tables.append(
                (blk, sql_table, clean_df, columns_schema, col_name_map)
            )

        if not prepared_tables:
            return {}

        if settings.DUCKDB_BACKEND == "s3_parquet":
            s3 = S3StorageService()
            prefix = settings.DUCKDB_S3_PARQUET_PREFIX.strip().strip("/") or "rag/tabular"
            for blk, sql_table, clean_df, columns_schema, col_name_map in prepared_tables:
                parquet_bytes = self._export_df_to_parquet_bytes(clean_df)
                object_key = f"{prefix}/{sql_table}.parquet"
                s3_uri = self.run_async(
                    s3.upload_bytes(
                        object_key=object_key,
                        data=parquet_bytes,
                        content_type="application/vnd.apache.parquet",
                    )
                )
                if duckdb_client() is not None:
                    safe_table = sql_table.replace('"', '""')
                    safe_uri = s3_uri.replace("'", "''")
                    with duckdb_write_cursor() as con:
                        con.execute(
                            f'CREATE OR REPLACE VIEW "{safe_table}" AS '
                            f"SELECT * FROM read_parquet('{safe_uri}')"
                        )
                persisted[blk.table_name] = _PersistedDuckDBTable(
                    asset_key=f"{s3_uri}#{sql_table}",
                    sql_table=sql_table,
                    columns_schema=columns_schema,
                    col_name_map=col_name_map,
                )
            return persisted

        with duckdb_write_cursor(self.duckdb_path) as con:
            for blk, sql_table, clean_df, columns_schema, col_name_map in prepared_tables:
                safe_table = sql_table.replace('"', '""')
                con.register("_tmp_df", clean_df)
                try:
                    con.execute(
                        f'CREATE OR REPLACE TABLE "{safe_table}" AS SELECT * FROM _tmp_df'
                    )
                finally:
                    con.unregister("_tmp_df")
                persisted[blk.table_name] = _PersistedDuckDBTable(
                    asset_key=f"duckdb://default#{sql_table}",
                    sql_table=sql_table,
                    columns_schema=columns_schema,
                    col_name_map=col_name_map,
                )
        return persisted

    @staticmethod
    def _export_df_to_parquet_bytes(df: pd.DataFrame) -> bytes:
        """Serialize a DataFrame into Parquet bytes using an isolated in-memory DuckDB instance."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            pq_path = Path(tmp_dir) / "table.parquet"
            escaped_path = pq_path.as_posix().replace("'", "''")
            mem_con = duckdb.connect(":memory:")
            try:
                mem_con.register("_pq_df", df)
                mem_con.execute(
                    f"COPY _pq_df TO '{escaped_path}' (FORMAT PARQUET)"
                )
            finally:
                mem_con.close()
            return pq_path.read_bytes()

    # ------------------------------------------------------------------
    # Stage 4: Schema-Aware Chunking & Token-Capped Emission
    # ------------------------------------------------------------------
    def _profile_table(
        self,
        blk: DetectedBlock,
        df: pd.DataFrame,
        fks: dict[str, tuple[DetectedBlock, str]],
        asset_key: str | None = None,
    ) -> str:
        lines = [
            f"Table: {blk.title} (Sheet: {blk.sheet_name}, Rows: {len(df)}, Columns: {len(df.columns)})",
        ]
        if asset_key:
            lines.append(f"SQL Table Ref: {asset_key}")
        lines.append("Columns:")
        for col in df.columns:
            col_str = str(col)
            s = df[col].dropna()
            dtype = str(df[col].dtype)
            if pd.api.types.is_numeric_dtype(s) and len(s) > 0:
                detail = (
                    f"range [{s.min():,.2f}, {s.max():,.2f}]"
                    if pd.api.types.is_float_dtype(s)
                    else f"range [{s.min()}, {s.max()}]"
                )
            elif len(s) > 0 and s.nunique() <= 8:
                detail = f"values: {', '.join(str(v) for v in s.unique()[:8])}"
            else:
                detail = f"{s.nunique()} unique values"
            fk_note = (
                f" [FK -> {fks[col_str][0].sheet_name}.{fks[col_str][1]}]"
                if col_str in fks
                else ""
            )
            lines.append(f"- {col_str} ({dtype}): {detail}{fk_note}")
        if fks:
            rel_str = ", ".join(
                f"{c} -> {pb.sheet_name}.{pk}" for c, (pb, pk) in fks.items()
            )
            lines.append(f"Relationships: {rel_str}")
        return "\n".join(lines)

    def _enrich_with_fks(
        self, df: pd.DataFrame, fks: dict[str, tuple[DetectedBlock, str]]
    ) -> pd.DataFrame:
        enriched = df.copy()
        join_key = "__tabular_fk_join_key__"

        for fk_col, (parent_blk, pk_col) in fks.items():
            if parent_blk.df is None or fk_col not in enriched.columns:
                continue
            parent_df = parent_blk.df
            if pk_col not in parent_df.columns:
                continue

            disp_cols = [
                str(c)
                for c in parent_df.columns
                if str(c) != pk_col
                and any(
                    k in str(c).lower()
                    for k in ("name", "title", "tier", "category", "region", "industry")
                )
            ][:3]
            new_cols = [c for c in disp_cols if c not in enriched.columns]
            if not new_cols:
                continue

            lookup = parent_df[new_cols].copy()
            lookup[join_key] = self._normalize_join_key(parent_df[pk_col])
            lookup = lookup.dropna(subset=[join_key]).drop_duplicates(subset=[join_key])

            enriched[join_key] = self._normalize_join_key(enriched[fk_col])
            enriched = enriched.merge(lookup, on=join_key, how="left")
            enriched = enriched.drop(columns=[join_key])

        return enriched

    def _choose_group_keys(
        self, df: pd.DataFrame, fks: dict[str, tuple[DetectedBlock, str]]
    ) -> list[str]:
        keys: list[str] = []
        if fks:
            fk_cols = sorted(
                fks.keys(),
                key=lambda c: (
                    0 if any(k in c.lower() for k in ("customer", "account", "client", "user")) else 1,
                    c,
                ),
            )
            keys.append(fk_cols[0])
        for col in df.columns:
            col_str = str(col)
            if (
                col_str.lower() in ("quarter", "fiscal_quarter", "month", "year")
                and df[col].nunique() <= 12
            ):
                keys.append(col_str)
                break
        if keys:
            return keys
        for col in df.columns:
            if self._is_text_series(df[col]) and 2 <= df[col].nunique() <= 25:
                return [str(col)]
        return []

    def _build_group_summary(
        self, blk: DetectedBlock, group_label: str, gdf: pd.DataFrame
    ) -> str:
        parts = [f"{blk.title} | {group_label}: {len(gdf)} rows."]
        for col in gdf.columns:
            col_str = str(col)
            cl = col_str.lower()
            if pd.api.types.is_numeric_dtype(gdf[col]) and not cl.endswith("_id"):
                s = gdf[col].dropna()
                if s.empty:
                    continue
                if any(
                    k in cl
                    for k in ("amount", "revenue", "total", "sales", "qty", "quantity", "units")
                ):
                    parts.append(f"sum({col_str})={s.sum():,.2f}")
                elif any(k in cl for k in ("price", "rate", "avg")):
                    parts.append(f"avg({col_str})={s.mean():,.2f}")
            elif (
                self._is_text_series(gdf[col])
                and 1 <= gdf[col].nunique() <= 5
                and any(k in cl for k in ("status", "outcome", "tier", "type", "region"))
            ):
                vc = ", ".join(f"{k}: {v}" for k, v in gdf[col].value_counts().items())
                parts.append(f"{col_str} [{vc}]")
        return " ".join(parts)

    def _format_df(self, df: pd.DataFrame) -> str:
        clean = df.astype(object).where(df.notna(), "")
        if self.table_format == "html":
            return clean.to_html(index=False, border=0)
        return clean.to_markdown(index=False)

    def _split_df_by_tokens(self, df: pd.DataFrame, header_text: str) -> list[pd.DataFrame]:
        if df.empty:
            return []

        budget = max(120, self.max_tokens - len(self._enc.encode(header_text)) - 30)

        # O(N): measure header overhead once, then accumulate per-row token costs
        header_overhead = len(self._enc.encode(self._format_df(df.iloc[:0]))) + 2
        row_token_costs: list[int] = []
        clean_df = df.astype(object).where(df.notna(), "")
        for row_tuple in clean_df.itertuples(index=False, name=None):
            if self.table_format == "html":
                row_str = "<tr>" + "".join(f"<td>{v}</td>" for v in row_tuple) + "</tr>\n"
            else:
                row_str = "| " + " | ".join(str(v) for v in row_tuple) + " |\n"
            row_token_costs.append(len(self._enc.encode(row_str)))

        parts: list[pd.DataFrame] = []
        start_idx = 0
        running_tokens = header_overhead
        for i, row_tokens in enumerate(row_token_costs):
            if i > start_idx and running_tokens + row_tokens > budget:
                parts.append(df.iloc[start_idx:i])
                start_idx = i
                running_tokens = header_overhead + row_tokens
            else:
                running_tokens += row_tokens

        if start_idx < len(df):
            parts.append(df.iloc[start_idx:])
        return parts

    def _emit_table_children(
        self,
        document_id: UUID,
        blk: DetectedBlock,
        enriched_df: pd.DataFrame,
        fks: dict[str, tuple[DetectedBlock, str]],
        base_path: str,
        doc_source: str,
        file_hash: str,
        parent_id: UUID | None,
        asset_id: str,
        asset_key: str | None,
    ) -> list[DocumentChunk]:
        children: list[DocumentChunk] = []

        if len(enriched_df) <= self.small_table_row_limit:
            sub_dfs = self._split_df_by_tokens(enriched_df, base_path)
            for part_idx, sdf in enumerate(sub_dfs, start=1):
                suffix = f" [Part {part_idx}/{len(sub_dfs)}]" if len(sub_dfs) > 1 else ""
                summary = self._build_group_summary(blk, f"Table{suffix}", sdf)
                cid = self._require_uuid(
                    f"{doc_source}:{blk.sheet_name}:tbl:{blk.block_idx}:p{part_idx}"
                )
                children.append(
                    DocumentChunk(
                        document_id=document_id,
                        id=cid,
                        type="table",
                        embed_text=f"{base_path}{suffix}\n{summary}",
                        content=self._format_df(sdf),
                        metadata=DocumentMetadata(
                            source=doc_source,
                            page=blk.sheet_idx,
                            path=f"{base_path}{suffix}",
                            parent_id=parent_id,
                            content_hash=file_hash,
                        ),
                        asset_metadata=AssetMetadata(
                            bbox=blk.bbox, asset_id=asset_id, asset_key=asset_key
                        ),
                    )
                )
        else:
            group_keys = self._choose_group_keys(enriched_df, fks)
            grouped = (
                enriched_df.groupby(group_keys, sort=True, dropna=False)
                if group_keys
                else [("All", enriched_df)]
            )
            for g_key, gdf in grouped:
                g_tuple = g_key if isinstance(g_key, tuple) else (g_key,)
                key_label = (
                    " | ".join(f"{col}={val}" for col, val in zip(group_keys, g_tuple))
                    if group_keys
                    else "All"
                )
                name_col = next(
                    (
                        str(c)
                        for c in gdf.columns
                        if str(c).lower() in ("customer_name", "account_name", "name")
                    ),
                    None,
                )
                if name_col and pd.notna(gdf[name_col].iloc[0]):
                    key_label = f"{gdf[name_col].iloc[0]} ({key_label})"

                summary = self._build_group_summary(blk, key_label, gdf)
                sub_dfs = self._split_df_by_tokens(gdf, summary)
                for part_idx, sdf in enumerate(sub_dfs, start=1):
                    suffix = f" [Part {part_idx}/{len(sub_dfs)}]" if len(sub_dfs) > 1 else ""
                    path_str = f"{base_path} > {key_label}{suffix}"
                    cid = self._require_uuid(
                        f"{doc_source}:{blk.sheet_name}:tbl:{blk.block_idx}:{key_label}:p{part_idx}"
                    )
                    children.append(
                        DocumentChunk(
                            document_id=document_id,
                            id=cid,
                            type="table",
                            embed_text=f"{path_str}\n{summary}",
                            content=self._format_df(sdf),
                            metadata=DocumentMetadata(
                                source=doc_source,
                                page=blk.sheet_idx,
                                path=path_str,
                                parent_id=parent_id,
                                content_hash=file_hash,
                            ),
                            asset_metadata=AssetMetadata(
                                bbox=blk.bbox, asset_id=asset_id, asset_key=asset_key
                            ),
                        )
                    )

        # Chain sibling chunks for context expansion
        for idx, ch in enumerate(children):
            if idx > 0:
                ch.metadata.prev_id = children[idx - 1].id
            if idx < len(children) - 1:
                ch.metadata.next_id = children[idx + 1].id

        return children

    def _extract_chart_chunks(
        self,
        ws: Worksheet | Chartsheet,
        sheet_name: str,
        sheet_idx: int,
        doc_source: str,
        file_hash: str,
        document_id: UUID,
        wb_val: openpyxl.Workbook | None = None,
    ) -> list[DocumentChunk]:
        chunks: list[DocumentChunk] = []
        raw_charts: list[Any] = list(getattr(ws, "_charts", []))

        for idx, ch in enumerate(raw_charts, start=1):
            title = self._extract_chart_title(
                ch,
                default=f"Chart {idx}",
                wb_val=wb_val,
                default_sheet=sheet_name,
            )

            series_entries: list[tuple[str, list[Any], list[Any]]] = []
            for s_idx, series in enumerate(getattr(ch, "series", []), start=1):
                s_name = self._extract_series_title(
                    series,
                    wb_val=wb_val,
                    default_sheet=sheet_name,
                    fallback=f"Series {s_idx}",
                )
                cat_obj = getattr(series, "cat", None) or getattr(series, "xVal", None)
                val_obj = getattr(series, "val", None) or getattr(series, "yVal", None)
                cats = self._resolve_axis_values(
                    cat_obj,
                    wb_val=wb_val,
                    default_sheet=sheet_name,
                )
                vals = self._resolve_axis_values(
                    val_obj,
                    wb_val=wb_val,
                    default_sheet=sheet_name,
                )
                series_entries.append((s_name, cats, vals))

            anchor_obj = getattr(ch, "anchor", None)
            from_anchor = getattr(anchor_obj, "_from", None)
            to_anchor = getattr(anchor_obj, "to", None)
            if from_anchor is not None:
                end_anchor = to_anchor if to_anchor is not None else from_anchor
                bbox = [
                    int(from_anchor.col) + 1,
                    int(from_anchor.row) + 1,
                    int(end_anchor.col) + 1,
                    int(end_anchor.row) + 1,
                ]
            else:
                bbox = []

            chart_type = type(ch).__name__
            text = self._format_resolved_chart_text(
                title=title,
                chart_type=chart_type,
                sheet_name=sheet_name,
                series_entries=series_entries,
            )
            series_names = ", ".join(name for name, _, _ in series_entries)
            embed_header = f"{sheet_name} > Chart > {title}"
            if series_names:
                embed_header += f" ({series_names})"

            chunks.append(
                DocumentChunk(
                    document_id=document_id,
                    id=self._require_uuid(f"{doc_source}:{sheet_name}:chart:{idx}"),
                    type="text",
                    embed_text=f"{embed_header}\n{text[:1200]}",
                    content=text,
                    metadata=DocumentMetadata(
                        source=doc_source,
                        page=sheet_idx,
                        path=f"{sheet_name} > Chart > {title}",
                        content_hash=file_hash,
                    ),
                    asset_metadata=AssetMetadata(
                        bbox=bbox,
                        asset_id=self.build_asset_id(
                            source=doc_source,
                            content_hash=file_hash,
                            asset_counter=idx,
                        ),
                        asset_key=None,
                    ),
                )
            )
        return chunks

    @staticmethod
    def _parse_excel_range_ref(
        formula: str,
        default_sheet: str,
    ) -> tuple[str, str] | None:
        cleaned = (formula or "").strip().lstrip("=")
        if not cleaned or "!" not in cleaned:
            if cleaned and re.match(r"^\$?[A-Za-z]{1,3}\$?\d+(?::\$?[A-Za-z]{1,3}\$?\d+)?$", cleaned):
                return default_sheet, cleaned
            return None
        sheet_part, range_part = cleaned.rsplit("!", 1)
        sheet_name = sheet_part.strip()
        if len(sheet_name) >= 2 and sheet_name[0] == "'" and sheet_name[-1] == "'":
            sheet_name = sheet_name[1:-1].replace("''", "'")
        range_clean = range_part.strip()
        if not sheet_name or not range_clean:
            return None
        return sheet_name, range_clean

    def _read_workbook_range_values(
        self,
        formula: str | None,
        *,
        wb_val: openpyxl.Workbook | None,
        default_sheet: str,
    ) -> list[Any]:
        if not formula or wb_val is None:
            return []
        parsed = self._parse_excel_range_ref(formula, default_sheet)
        if parsed is None:
            return []
        target_sheet, range_str = parsed
        if target_sheet not in wb_val.sheetnames:
            return []
        ws = wb_val[target_sheet]
        if not isinstance(ws, Worksheet):
            return []
        try:
            min_col, min_row, max_col, max_row = range_boundaries(range_str)
        except ValueError:
            return []

        values: list[Any] = []
        # Cap huge ranges defensively (up to 500 cells) so malformed whole-column refs (e.g. B:B) stay fast
        cell_count = 0
        for row in ws.iter_rows(
            min_row=min_row,
            max_row=min(max_row, min_row + 499),
            min_col=min_col,
            max_col=min(max_col, min_col + 199),
            values_only=True,
        ):
            for val in row:
                if isinstance(val, str) and val.startswith("="):
                    values.append(None)
                else:
                    values.append(val)
                cell_count += 1
                if cell_count >= 500:
                    return values
        return values

    def _resolve_axis_values(
        self,
        axis_obj: Any,
        *,
        wb_val: openpyxl.Workbook | None,
        default_sheet: str,
    ) -> list[Any]:
        if axis_obj is None:
            return []

        # 1. Prefer cached values embedded in Excel chart XML (exact plotted labels/numbers)
        for ref_attr, cache_attr in (
            ("strRef", "strCache"),
            ("numRef", "numCache"),
        ):
            ref = getattr(axis_obj, ref_attr, None)
            if ref is None:
                continue
            cache = getattr(ref, cache_attr, None)
            pts = list(getattr(cache, "pt", None) or []) if cache is not None else []
            if pts:
                ordered = sorted(pts, key=lambda p: getattr(p, "idx", 0) or 0)
                return [self._coerce_chart_value(getattr(p, "v", None)) for p in ordered]
            # Fallback: resolve range formula directly from evaluated workbook
            formula = getattr(ref, "f", None)
            if formula:
                vals = self._read_workbook_range_values(
                    str(formula),
                    wb_val=wb_val,
                    default_sheet=default_sheet,
                )
                if vals:
                    return vals

        multi_ref = getattr(axis_obj, "multiLvlStrRef", None)
        if multi_ref is not None:
            mcache = getattr(multi_ref, "multiLvlStrCache", None)
            lvls = list(getattr(mcache, "lvl", None) or []) if mcache is not None else []
            if lvls:
                per_idx: dict[int, list[str]] = {}
                for lvl in lvls:
                    for p in getattr(lvl, "pt", None) or []:
                        pidx = int(getattr(p, "idx", 0) or 0)
                        val = getattr(p, "v", None)
                        if val is not None and str(val).strip():
                            per_idx.setdefault(pidx, []).append(str(val).strip())
                if per_idx:
                    return [" / ".join(per_idx[k]) for k in sorted(per_idx.keys())]
            formula = getattr(multi_ref, "f", None)
            if formula:
                vals = self._read_workbook_range_values(
                    str(formula),
                    wb_val=wb_val,
                    default_sheet=default_sheet,
                )
                if vals:
                    return vals

        for lit_attr in ("strLit", "numLit"):
            lit = getattr(axis_obj, lit_attr, None)
            pts = list(getattr(lit, "pt", None) or []) if lit is not None else []
            if pts:
                ordered = sorted(pts, key=lambda p: getattr(p, "idx", 0) or 0)
                return [self._coerce_chart_value(getattr(p, "v", None)) for p in ordered]

        return []

    @staticmethod
    def _coerce_chart_value(raw: Any) -> Any:
        if raw is None:
            return None
        if isinstance(raw, (int, float)):
            return raw
        s = str(raw).strip()
        if not s:
            return None
        try:
            f = float(s)
            return int(f) if f.is_integer() and "." not in s else f
        except ValueError:
            return s

    @staticmethod
    def _format_chart_cell(val: Any) -> str:
        if val is None:
            return ""
        if isinstance(val, float):
            if val.is_integer():
                return f"{int(val):,}"
            return f"{val:,.4f}".rstrip("0").rstrip(".")
        if isinstance(val, int):
            return f"{val:,}"
        return str(val).replace("\n", " ").replace("|", "\\|").strip()[:80]

    def _format_resolved_chart_text(
        self,
        *,
        title: str,
        chart_type: str,
        sheet_name: str,
        series_entries: list[tuple[str, list[Any], list[Any]]],
    ) -> str:
        lines: list[str] = [f"Chart: {title} ({chart_type}) on sheet '{sheet_name}'."]
        if not series_entries or all(not vals for _, _, vals in series_entries):
            lines.append("Chart contains no resolved data points in the workbook.")
            return "\n".join(lines)

        # Shared category axis (use longest non-empty category list)
        categories: list[Any] = []
        for _, cats, _ in series_entries:
            if len(cats) > len(categories):
                categories = cats

        max_points = max(
            len(categories),
            *(len(vals) for _, _, vals in series_entries),
        )
        if not categories:
            categories = [f"Point {i}" for i in range(1, max_points + 1)]

        # Per-series numeric summary stats (min, max with category label, sum, avg)
        stat_lines: list[str] = []
        for s_name, s_cats, s_vals in series_entries:
            active_cats = s_cats or categories
            numeric_pairs: list[tuple[str, float]] = []
            for idx_pt, v in enumerate(s_vals):
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    label = (
                        self._format_chart_cell(active_cats[idx_pt])
                        if idx_pt < len(active_cats) and active_cats[idx_pt] is not None
                        else f"#{idx_pt + 1}"
                    )
                    numeric_pairs.append((label, float(v)))
            if numeric_pairs:
                nums = [p[1] for p in numeric_pairs]
                min_pair = min(numeric_pairs, key=lambda p: p[1])
                max_pair = max(numeric_pairs, key=lambda p: p[1])
                total = sum(nums)
                avg = total / len(nums)
                stat_lines.append(
                    f"- {s_name}: {len(nums)} points | "
                    f"min={self._format_chart_cell(min_pair[1])} ({min_pair[0]}), "
                    f"max={self._format_chart_cell(max_pair[1])} ({max_pair[0]}), "
                    f"sum={self._format_chart_cell(total)}, "
                    f"avg={self._format_chart_cell(avg)}"
                )
        if stat_lines:
            lines.append("Series Summary:\n" + "\n".join(stat_lines))

        # Markdown table of actual resolved (Category | Series...) values
        headers = ["Category", *[name for name, _, _ in series_entries]]
        table_lines = [
            "| " + " | ".join(h.replace("|", "\\|") for h in headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
        ]

        # If wide/long series (> 40 points), include first 20 + last 15 rows so token size stays clean
        if max_points <= 40:
            row_indices = list(range(max_points))
            omitted = 0
        else:
            row_indices = list(range(20)) + [-1] + list(range(max_points - 15, max_points))
            omitted = max_points - 35

        for r_idx in row_indices:
            if r_idx == -1:
                table_lines.append(
                    "| " + " | ".join([f"... ({omitted} intermediate points omitted) ..."] + ["..."] * len(series_entries)) + " |"
                )
                continue
            cat_str = (
                self._format_chart_cell(categories[r_idx])
                if r_idx < len(categories)
                else f"Point {r_idx + 1}"
            )
            row_cells = [cat_str]
            for _, _, vals in series_entries:
                cell = self._format_chart_cell(vals[r_idx]) if r_idx < len(vals) else ""
                row_cells.append(cell)
            table_lines.append("| " + " | ".join(row_cells) + " |")

        lines.append("Data Table:\n" + "\n".join(table_lines))
        return "\n\n".join(lines)

    def _extract_series_title(
        self,
        series: Any,
        *,
        wb_val: openpyxl.Workbook | None,
        default_sheet: str,
        fallback: str,
    ) -> str:
        tx = getattr(series, "tx", None)
        if tx is None:
            return fallback
        plain_v = getattr(tx, "v", None)
        if plain_v is not None and str(plain_v).strip():
            return str(plain_v).strip()
        str_ref = getattr(tx, "strRef", None)
        if str_ref is not None:
            str_cache = getattr(str_ref, "strCache", None)
            pts = list(getattr(str_cache, "pt", None) or []) if str_cache is not None else []
            if pts:
                val = getattr(pts[0], "v", None)
                if val is not None and str(val).strip():
                    return str(val).strip()
            formula = getattr(str_ref, "f", None)
            if formula:
                vals = self._read_workbook_range_values(
                    str(formula),
                    wb_val=wb_val,
                    default_sheet=default_sheet,
                )
                for v in vals:
                    if v is not None and str(v).strip():
                        return str(v).strip()
        return fallback

    def _extract_chart_title(
        self,
        chart: Any,
        default: str,
        *,
        wb_val: openpyxl.Workbook | None = None,
        default_sheet: str = "",
    ) -> str:
        title_obj = getattr(chart, "title", None)
        tx = getattr(title_obj, "tx", None)
        if tx is None:
            return default

        rich = getattr(tx, "rich", None)
        if rich is not None:
            text = "".join(
                str(t)
                for p in getattr(rich, "p", [])
                for r in getattr(p, "r", [])
                if (t := getattr(r, "t", None))
            ).strip()
            if text:
                return text

        str_ref = getattr(tx, "strRef", None)
        if str_ref is not None:
            str_cache = getattr(str_ref, "strCache", None)
            if str_cache is not None:
                cached = "".join(
                    str(v)
                    for pt in getattr(str_cache, "pt", [])
                    if (v := getattr(pt, "v", None))
                ).strip()
                if cached:
                    return cached
            formula = getattr(str_ref, "f", None)
            if formula:
                vals = self._read_workbook_range_values(
                    str(formula),
                    wb_val=wb_val,
                    default_sheet=default_sheet,
                )
                resolved = " ".join(str(v).strip() for v in vals if v is not None and str(v).strip()).strip()
                if resolved:
                    return resolved

        plain_v = getattr(tx, "v", None)
        if plain_v:
            return str(plain_v).strip()

        return default

    def _extract_image_tasks(
        self,
        ws: Worksheet,
        sheet_name: str,
        sheet_idx: int,
        doc_source: str,
        file_hash: str,
        document_id: UUID,
        grid: dict[tuple[int, int], Any],
        sheet_blocks: list[DetectedBlock],
    ) -> list[ImageTask]:
        """Extract attached non-native worksheet images with surrounding cell/sheet context."""
        image_tasks: list[ImageTask] = []
        raw_images: list[Any] = list(getattr(ws, "_images", []))

        for idx, xl_img in enumerate(raw_images, start=1):
            try:
                raw_bytes: bytes = xl_img._data()
                with Image.open(BytesIO(raw_bytes)) as opened:
                    pil_img = opened.copy()
            except (UnidentifiedImageError, OSError, AttributeError, ValueError) as exc:
                logger.warning(
                    "Skipping unreadable image #%d on sheet '%s': %s",
                    idx,
                    sheet_name,
                    exc,
                )
                continue

            if not self.is_meaningful_image(pil_img):
                continue

            anchor_obj = getattr(xl_img, "anchor", None)
            from_anchor = getattr(anchor_obj, "_from", None)
            to_anchor = getattr(anchor_obj, "to", None)
            if from_anchor is not None:
                end_anchor = to_anchor if to_anchor is not None else from_anchor
                bbox = [
                    int(from_anchor.col) + 1,
                    int(from_anchor.row) + 1,
                    int(end_anchor.col) + 1,
                    int(end_anchor.row) + 1,
                ]
            else:
                bbox = []

            hierarchy_path, caption, context_hint = self._extract_image_context(
                sheet_name=sheet_name,
                bbox=bbox,
                grid=grid,
                sheet_blocks=sheet_blocks,
            )

            img_chunk = DocumentChunk(
                document_id=document_id,
                id=self._require_uuid(f"{doc_source}:{sheet_name}:image:{idx}"),
                type="image",
                embed_text=caption,
                content=caption,
                metadata=DocumentMetadata(
                    source=doc_source,
                    page=sheet_idx,
                    path=hierarchy_path,
                    content_hash=file_hash,
                ),
                asset_metadata=AssetMetadata(
                    bbox=bbox,
                    asset_id=self.build_asset_id(
                        source=doc_source,
                        content_hash=file_hash,
                        asset_counter=idx,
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

        return image_tasks

    def _extract_image_context(
        self,
        sheet_name: str,
        bbox: list[int],
        grid: dict[tuple[int, int], Any],
        sheet_blocks: list[DetectedBlock],
    ) -> tuple[str, str | None, str]:
        """Gather nearby cell text and sheet block titles around an attached image."""
        nearby_texts: list[str] = []
        seen_texts: set[str] = set()

        if len(bbox) == 4:
            min_c, min_r, max_c, _ = bbox
            # Cells up to 3 rows directly above the image
            for r in range(max(1, min_r - 3), min_r):
                for c in range(max(1, min_c - 1), max_c + 2):
                    val = grid.get((r, c))
                    if val is not None:
                        s = str(val).strip()
                        if s and s not in seen_texts:
                            seen_texts.add(s)
                            nearby_texts.append(s)
            # Cells up to 2 columns to the left of the image top-left
            for r in range(min_r, min_r + 2):
                for c in range(max(1, min_c - 2), min_c):
                    val = grid.get((r, c))
                    if val is not None:
                        s = str(val).strip()
                        if s and s not in seen_texts:
                            seen_texts.add(s)
                            nearby_texts.append(s)

        # Find nearest titled block on the same sheet above or near the image
        nearest_title: str | None = None
        block_titles: list[str] = []
        img_top_row = bbox[1] if len(bbox) == 4 else None
        best_dist: int | None = None

        for blk in sheet_blocks:
            title = blk.title.strip() if blk.title else ""
            if title and title != sheet_name and title not in block_titles:
                block_titles.append(title)
            if title and title != sheet_name and img_top_row is not None and len(blk.bbox) == 4:
                blk_bottom_row = blk.bbox[3]
                if blk_bottom_row <= img_top_row:
                    dist = img_top_row - blk_bottom_row
                    if best_dist is None or dist < best_dist:
                        best_dist = dist
                        nearest_title = title

        hierarchy_path = (
            f"{sheet_name} > {nearest_title} > Image"
            if nearest_title
            else f"{sheet_name} > Image"
        )

        caption: str | None = None
        if nearby_texts:
            joined = " | ".join(nearby_texts)
            caption = joined[:160]

        context_lines = [f"Sheet: {sheet_name}", f"Section: {hierarchy_path}"]
        if block_titles:
            context_lines.append(f"Sheet tables/sections: {', '.join(block_titles[:6])}")
        if nearby_texts:
            context_lines.append(f"Nearby cells: {' | '.join(nearby_texts)[:300]}")

        return hierarchy_path, caption, "\n".join(context_lines)
