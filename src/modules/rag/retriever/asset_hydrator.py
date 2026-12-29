import asyncio
from loguru import logger
from uuid import UUID

from core.settings import settings
from database.s3_service import S3StorageService
from modules.rag.chunkings.schema import TabularTableMeta
from modules.rag.ingestion_pipeline.model import TabularTable
from modules.rag.retrieval_pipeline.repository import RetrieverRepository
from modules.rag.retriever.schema import RetrievedChunk


class AssetHydrator:
    """Deterministically hydrate final reranked chunks with presigned S3 image URLs 
    and Postgres DuckDB table schemas (zero N+1 queries).
    """

    def __init__(
        self,
        retriever_repo: RetrieverRepository | None = None,
        s3: S3StorageService | None = None,
        url_expires_in: int | None = None,
    ):
        self.retriever_repo = retriever_repo
        self.s3 = s3 or S3StorageService()
        self.url_expires_in = (
            url_expires_in if url_expires_in is not None else settings.EXPIRES_IN
        )


    async def hydrate(self, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Attach `image_url` for S3 image assets and `tabular_schema` for DuckDB table chunks."""
        if not chunks:
            return []

        image_targets: list[tuple[int, str]] = []
        tabular_targets: list[tuple[int, UUID | None, str]] = []

        for idx, chunk in enumerate(chunks):
            asset_key = (
                chunk.asset_metadata.asset_key
                if chunk.asset_metadata is not None
                else None
            )
            if not asset_key:
                continue

            s3_object_key = self._extract_s3_object_key(asset_key)
            if s3_object_key is not None and chunk.chunk_type == "image":
                image_targets.append((idx, s3_object_key))
                continue

            duckdb_table = self._extract_duckdb_table_name(asset_key)
            if duckdb_table is not None:
                tabular_targets.append((idx, chunk.document_id, duckdb_table))

        if not image_targets and not tabular_targets:
            return list(chunks)

        image_urls_by_idx, tabular_schemas_by_idx = await asyncio.gather(
            self._sign_image_urls(image_targets),
            self._fetch_tabular_schemas(tabular_targets),
        )

        hydrated: list[RetrievedChunk] = []
        for idx, chunk in enumerate(chunks):
            updates: dict = {}
            if idx in image_urls_by_idx:
                updates["image_url"] = image_urls_by_idx[idx]
            if idx in tabular_schemas_by_idx:
                updates["tabular_schema"] = tabular_schemas_by_idx[idx]

            hydrated.append(chunk.model_copy(update=updates) if updates else chunk)

        return hydrated


    async def _sign_image_urls(
        self,
        image_targets: list[tuple[int, str]],
    ) -> dict[int, str]:
        if not image_targets:
            return {}

        async def _sign_one(idx: int, object_key: str) -> tuple[int, str | None]:
            try:
                url = await self.s3.generate_download_url(
                    object_key=object_key,
                    expires_in=self.url_expires_in,
                )
                return idx, url
            except Exception as exc:
                logger.warning(
                    "Failed to generate presigned download URL for '{}' ({}: {}).",
                    object_key,
                    type(exc).__name__,
                    exc,
                )
                return idx, None

        signed = await asyncio.gather(
            *(_sign_one(idx, key) for idx, key in image_targets)
        )
        return {idx: url for idx, url in signed if url is not None}


    async def _fetch_tabular_schemas(
        self,
        tabular_targets: list[tuple[int, UUID | None, str]],
    ) -> dict[int, TabularTableMeta]:
        if not tabular_targets or self.retriever_repo is None:
            return {}

        unique_table_names = list(dict.fromkeys(tbl for _, _, tbl in tabular_targets))
        unique_doc_ids = list(
            dict.fromkeys(doc_id for _, doc_id, _ in tabular_targets if doc_id is not None)
        )

        try:
            rows = await self.retriever_repo.get_tabular_tables_by_names(
                table_names=unique_table_names,
                document_ids=unique_doc_ids or None,
            )
        except Exception as exc:
            logger.warning(
                "Failed to hydrate tabular table schemas from Postgres ({}: {}).",
                type(exc).__name__,
                exc,
            )
            return {}

        by_doc_and_name: dict[tuple[UUID, str], TabularTableMeta] = {}
        by_name: dict[str, TabularTableMeta] = {}
        for row in rows:
            meta = self._row_to_meta(row)
            by_doc_and_name[(row.document_id, row.duckdb_table_name)] = meta
            by_name.setdefault(row.duckdb_table_name, meta)

        resolved: dict[int, TabularTableMeta] = {}
        for idx, doc_id, table_name in tabular_targets:
            meta = (
                by_doc_and_name.get((doc_id, table_name))
                if doc_id is not None
                else None
            ) or by_name.get(table_name)
            if meta is not None:
                resolved[idx] = meta

        return resolved


    @staticmethod
    def _extract_s3_object_key(asset_key: str) -> str | None:
        if not asset_key.startswith("s3://"):
            return None
        remainder = asset_key[5:]
        if "/" not in remainder:
            return None
        _, object_key = remainder.split("/", 1)
        return object_key or None


    @staticmethod
    def _extract_duckdb_table_name(asset_key: str) -> str | None:
        if "#" not in asset_key:
            return None
        if asset_key.startswith("duckdb://") or (
            asset_key.startswith("s3://") and ".parquet#" in asset_key
        ):
            _, table_name = asset_key.split("#", 1)
            return table_name or None
        return None


    @staticmethod
    def _row_to_meta(row: TabularTable) -> TabularTableMeta:
        return TabularTableMeta(
            chunk_id=row.chunk_id,
            sheet_name=row.sheet_name,
            table_title=row.table_title,
            duckdb_table_name=row.duckdb_table_name,
            row_count=row.row_count,
            column_count=row.column_count,
            columns_schema=list(row.columns_schema or []),
            relationships_meta=dict(row.relationships_meta or {}),
        )
