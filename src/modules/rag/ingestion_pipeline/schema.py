from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import ConfigDict, Field, model_validator

from modules.rag.chunkings.schema import PDFTriage
from modules.rag.embeddings.dedup import DedupResult
from modules.rag.ingestion_pipeline.model import AssetType, IngestionStatus
from base.schema import BaseSchema


# CONSTANTS
ALLOWED_IMAGE_MIME_TYPES: frozenset[str] = frozenset({
    "image/png",
    "image/jpeg",
    "image/webp",
    "image/gif",
})

ALLOWED_MIME_TYPES: frozenset[str] = frozenset({
    # Direct Chat Images (multimodal vision; skipped by RAG chunking)
    *ALLOWED_IMAGE_MIME_TYPES,
    # PDF
    "application/pdf",
    # Markdown & Plain Text
    "text/markdown",
    "text/x-markdown",
    "text/plain",
    # Tabular (Excel / CSV / TSV)
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "application/vnd.ms-excel.sheet.macroenabled.12",
    "text/csv",
    "application/csv",
    "application/vnd.ms-excel",
    "text/tab-separated-values",
    # Code (EXT_TO_LANG)
    "text/x-python",
    "application/x-python-code",
    "text/javascript",
    "application/javascript",
    "text/typescript",
    "application/typescript",
    "text/x-java-source",
    "text/x-java",
    "text/x-go",
    "text/rust",
    "text/x-rust",
    "application/sql",
    "text/x-sql",
    "application/x-sh",
    "text/x-shellscript",
    "application/json",
    "application/yaml",
    "text/yaml",
    "text/x-yaml",
    "application/x-yaml",
})


def is_image_mime_type(mime_type: str | None) -> bool:
    """Return True when ``mime_type`` is a supported direct chat image type."""
    if not mime_type:
        return False
    return mime_type.lower().strip() in ALLOWED_IMAGE_MIME_TYPES


# =====================================================================
# Request Schemas
# =====================================================================
class IngestionRequest(BaseSchema):
    """Input payload for ingesting a URL, local file/directory, or pre-uploaded S3 object."""
    # Exactly one of `target` (URL/path/dir) or `storage_key` (pre-uploaded S3 object) must be set
    target: str | None = Field(
        default=None,
        description="HTTP(S) URL, local file path, or local directory path.",
    )
    storage_key: str | None = Field(
        default=None,
        max_length=512,
        description="Existing S3 object key if the file was uploaded via presigned URL.",
    )

    # Optional overrides when ingesting from S3 or temp files
    source: str | None = Field(default=None, max_length=500)
    filename: str | None = Field(default=None, max_length=255)
    mime_type: str | None = Field(default=None, max_length=128)

    @model_validator(mode="after")
    def _validate_input_source(self) -> "IngestionRequest":
        if bool(self.target) == bool(self.storage_key):
            raise ValueError("Provide exactly one of 'target' or 'storage_key'.")
        return self


class UploadUrlRequest(BaseSchema):
    """Request a presigned S3 PUT URL before triggering ingestion by `storage_key`."""
    filename: str = Field(min_length=1, max_length=255)
    content_type: str = Field(min_length=1, max_length=128, description="S3 compatible mime type. E.g: image/jpg...")

    def validate_content_type(self) -> None:
        # call in service
        ct = self.content_type.lower().strip()
        if ct not in ALLOWED_MIME_TYPES:
            raise ValueError(f"Invalid file type: {ct}.")


class ConfirmUploadRequest(BaseSchema):
    source: str = Field(max_length=500, description="Document source URI (e.g. s3://bucket/key).")
    filename: str = Field(min_length=1, max_length=255, description="Actual file name.")
    file_type: str = Field(min_length=1, max_length=32, description="File extension without leading dot.")
    mime_type: str = Field(min_length=1, max_length=128, description="Validated MIME type.")
    storage_key: str = Field(min_length=1, max_length=512, description="S3 file object key.")
    conversation_id: UUID | None = Field(
        default=None,
        description="Optional conversation UUID to automatically scope this document to upon upload.",
    )
    folder_id: UUID | None = Field(
        default=None,
        description="Optional folder UUID to automatically scope this document to upon upload.",
    )

        
# =====================================================================
# Response Schemas
# =====================================================================
class UploadUrlResponse(BaseSchema):
    source: str
    filename: str
    file_type: str
    mime_type: str
    time_series: str
    storage_bucket: str
    storage_key: str
    upload_url: str
    expires_in: int


class ChunkAssetResponse(BaseSchema):
    """Maps 1:1 to `ingestion.chunk_assets` ORM model + optional presigned GET URL."""
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    user_id: UUID | None = None
    document_id: UUID
    chunk_id: UUID
    asset_id: str
    asset_type: AssetType
    storage_bucket: str
    storage_key: str
    mime_type: str
    file_size_bytes: int | None = None
    width: int | None = None
    height: int | None = None
    page: int | None = None
    bbox: list[int] | None = None
    vlm_description: str | None = None
    vlm_model: str | None = None
    download_url: str | None = Field(
        default=None,
        description="Optional presigned GET URL populated on demand.",
    )


class TabularTableResponse(BaseSchema):
    """Maps 1:1 to `ingestion.tabular_tables` ORM model."""
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    user_id: UUID | None = None
    document_id: UUID
    chunk_id: UUID | None = None
    sheet_name: str | None = None
    table_title: str | None = None
    duckdb_table_name: str
    row_count: int
    column_count: int
    columns_schema: list[dict[str, Any]] = Field(default_factory=list)
    relationships_meta: dict[str, Any] = Field(default_factory=dict)


class ChunkBreakdown(BaseSchema):
    """Lightweight chunk-count summary by type (no chunk text duplication)."""
    total: int = 0
    text: int = 0
    table: int = 0
    image: int = 0
    code: int = 0
    embedded: int = 0


class DocumentResponse(BaseSchema):
    """Maps 1:1 to `ingestion.documents` ORM model."""
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    user_id: UUID | None = None
    source: str
    filename: str
    file_type: str
    mime_type: str | None = None
    file_size_bytes: int | None = None
    storage_key: str | None = None
    status: IngestionStatus
    created_at: datetime
    updated_at: datetime


class IngestedDocumentResponse(BaseSchema):
    """Maps 1:1 to `ingestion.ingested_documents` ORM model."""
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    user_id: UUID | None = None
    document_id: UUID
    collection_name: str
    content_hash: str
    chunking_strategy: str | None = None
    pdf_triage: PDFTriage | None = None
    embedding_model: str | None = None
    chunk_count: int | None = None
    error_message: str | None = None
    ingested_at: datetime | None = None
    created_at: datetime
    updated_at: datetime


class IngestionDocumentResult(BaseSchema):
    """Per-file outcome returned by `IngestionPipeline`."""
    document: DocumentResponse
    ingested_document: IngestedDocumentResponse | None = None
    dedup: DedupResult
    chunks: ChunkBreakdown = Field(default_factory=ChunkBreakdown)
    assets: list[ChunkAssetResponse] = Field(default_factory=list)
    tabular_tables: list[TabularTableResponse] = Field(default_factory=list)
    duration_ms: float | None = None


class IngestionResponse(BaseSchema):
    """Top-level response supporting both single-file and directory/batch ingestion."""
    collection_name: str
    total_files: int
    succeeded: int = 0
    skipped_duplicates: int = 0
    failed: int = 0
    results: list[IngestionDocumentResult] = Field(default_factory=list)
    total_duration_ms: float | None = None
    