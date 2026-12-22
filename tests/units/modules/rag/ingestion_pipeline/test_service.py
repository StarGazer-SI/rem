from datetime import datetime, timezone
import hashlib
from io import BytesIO
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4, UUID

from botocore.exceptions import ClientError
from fastapi import HTTPException
from PIL import Image
import pytest
from sqlalchemy.exc import IntegrityError

from core.settings import settings
from modules.rag.chunkings.schema import (
    AssetMetadata,
    ChunkResult,
    DocumentChunk,
    DocumentMetadata,
    PDFTriage,
    TabularTableMeta,
)
from modules.rag.embeddings.dedup import DedupResult
from modules.rag.embeddings.schema import EmbeddedChunk
from modules.rag.ingestion_pipeline.model import (
    AssetType,
    Document,
    IngestedDocument,
    IngestionStatus,
)
from modules.rag.ingestion_pipeline.repository import IngestionRepository
from modules.rag.ingestion_pipeline.schema import (
    ConfirmUploadRequest,
    DocumentResponse,
    UploadUrlRequest,
    UploadUrlResponse,
)
from modules.rag.ingestion_pipeline.service import (
    MAX_FILE_SIZE_BYTES,
    IngestionPipelineService,
)


def _not_found_error() -> ClientError:
    return ClientError(
        {"Error": {"Code": "404", "Message": "Not Found"}},
        "HeadObject",
    )


def _confirm_item(**overrides) -> ConfirmUploadRequest:
    key = overrides.pop(
        "storage_key",
        f"rag/document/20261205T120000_{uuid4().hex[:8]}/report.pdf",
    )
    data = {
        "source": f"s3://{settings.S3_BUCKET_NAME}/{key}",
        "filename": "report.pdf",
        "file_type": "pdf",
        "mime_type": "application/pdf",
        "storage_key": key,
    }
    data.update(overrides)
    return ConfirmUploadRequest(**data)


def _hydrated_document(payload: dict) -> Document:
    now = datetime.now(timezone.utc)
    return Document(
        id=uuid4(),
        user_id=payload.get("user_id"),
        source=payload["source"],
        filename=payload["filename"],
        file_type=payload["file_type"],
        mime_type=payload["mime_type"],
        file_size_bytes=payload["file_size_bytes"],
        storage_key=payload["storage_key"],
        status=IngestionStatus.PENDING,
        created_at=now,
        updated_at=now,
    )


@pytest.fixture
def mock_db() -> MagicMock:
    session = MagicMock()
    session.commit = AsyncMock(return_value=None)
    session.rollback = AsyncMock(return_value=None)
    return session


@pytest.fixture
def mock_repo(mock_db: MagicMock) -> MagicMock:
    repo = MagicMock(spec=IngestionRepository)
    repo.db = mock_db
    repo.create_documents = AsyncMock(
        side_effect=lambda docs, user_id=None: [
            _hydrated_document({**d, "user_id": user_id if user_id is not None else d.get("user_id")})
            for d in docs
        ]
    )
    return repo


@pytest.fixture
def service(mock_repo: MagicMock) -> IngestionPipelineService:
    return IngestionPipelineService(ingestion_repo=mock_repo)


# =======================================================
# IngestionPipelineService.bulk_generate_upload_urls
# =======================================================


@pytest.mark.anyio
class TestBulkGenerateUploadUrls:
    async def test_happy_generates_presigned_urls_with_normalized_metadata(
        self,
        service: IngestionPipelineService,
        mock_s3_client: MagicMock,
    ) -> None:
        mock_s3_client.generate_presigned_url.side_effect = [
            "https://s3.example.test/signed-1",
            "https://s3.example.test/signed-2",
        ]
        uploads = [
            UploadUrlRequest(filename="Report.PDF", content_type="  Application/PDF  "),
            UploadUrlRequest(
                filename="metrics.xlsm",
                content_type="application/vnd.ms-excel.sheet.macroEnabled.12",
            ),
        ]

        results = await service.bulk_generate_upload_urls(uploads)

        assert len(results) == 2
        assert all(isinstance(r, UploadUrlResponse) for r in results)

        first, second = results
        assert first.filename == "Report.PDF"
        assert first.file_type == "pdf"
        assert first.mime_type == "application/pdf"
        assert first.storage_bucket == settings.S3_BUCKET_NAME
        assert first.storage_key == f"rag/document/{first.time_series}/Report.PDF"
        assert first.source == f"s3://{settings.S3_BUCKET_NAME}/{first.storage_key}"
        assert first.upload_url == "https://s3.example.test/signed-1"
        assert first.expires_in == settings.EXPIRES_IN

        assert second.filename == "metrics.xlsm"
        assert second.file_type == "xlsm"
        assert second.mime_type == "application/vnd.ms-excel.sheet.macroenabled.12"
        assert second.upload_url == "https://s3.example.test/signed-2"
        assert mock_s3_client.generate_presigned_url.await_count == 2

    async def test_happy_duplicate_filenames_in_same_batch_get_unique_storage_keys(
        self,
        service: IngestionPipelineService,
        mock_s3_client: MagicMock,
    ) -> None:
        uploads = [
            UploadUrlRequest(filename="report.pdf", content_type="application/pdf"),
            UploadUrlRequest(filename="report.pdf", content_type="application/pdf"),
        ]

        results = await service.bulk_generate_upload_urls(uploads)

        assert len(results) == 2
        assert results[0].storage_key != results[1].storage_key
        assert results[0].source != results[1].source

    async def test_edge_sanitizes_path_traversal_in_filename(
        self,
        service: IngestionPipelineService,
        mock_s3_client: MagicMock,
    ) -> None:
        uploads = [
            UploadUrlRequest(
                filename="../../etc/passwd.txt",
                content_type="text/plain",
            )
        ]

        results = await service.bulk_generate_upload_urls(uploads)

        assert len(results) == 1
        assert ".." not in results[0].storage_key
        assert results[0].storage_key.endswith("/passwd.txt")

    async def test_edge_sanitizes_unicode_and_special_chars_in_storage_key(
        self,
        service: IngestionPipelineService,
        mock_s3_client: MagicMock,
    ) -> None:
        uploads = [
            UploadUrlRequest(
                filename="Benji_Cañones_Junior_AI_Engineer_Resume-2.pdf",
                content_type="application/pdf",
            ),
            UploadUrlRequest(
                filename="my file (final) #1 & +2 [v2].pdf",
                content_type="application/pdf",
            ),
            UploadUrlRequest(
                filename="日本語ドキュメント.pdf",
                content_type="application/pdf",
            ),
        ]

        results = await service.bulk_generate_upload_urls(uploads)

        assert len(results) == 3
        # User-facing filename stays untouched while S3 storage_key is strictly ASCII-safe
        assert results[0].filename == "Benji_Cañones_Junior_AI_Engineer_Resume-2.pdf"
        assert results[0].storage_key.endswith(
            "/Benji_Canones_Junior_AI_Engineer_Resume-2.pdf"
        )
        assert results[1].filename == "my file (final) #1 & +2 [v2].pdf"
        assert results[1].storage_key.endswith("/my_file_final_1_2_v2.pdf")
        assert results[2].filename == "日本語ドキュメント.pdf"
        assert results[2].storage_key.endswith("/file.pdf")

    async def test_edge_skips_invalid_mime_types_and_generates_urls_for_valid_files(
        self,
        service: IngestionPipelineService,
        mock_s3_client: MagicMock,
    ) -> None:
        uploads = [
            UploadUrlRequest(filename="malware.exe", content_type="application/x-msdownload"),
            UploadUrlRequest(filename="notes.md", content_type="text/markdown"),
        ]

        results = await service.bulk_generate_upload_urls(uploads)

        assert len(results) == 1
        assert results[0].filename == "notes.md"
        assert results[0].file_type == "md"
        mock_s3_client.generate_presigned_url.assert_awaited_once()

    async def test_edge_extensionless_filename_uses_unknown_file_type(
        self,
        service: IngestionPipelineService,
        mock_s3_client: MagicMock,
    ) -> None:
        uploads = [UploadUrlRequest(filename="README", content_type="text/plain")]

        results = await service.bulk_generate_upload_urls(uploads)

        assert results[0].file_type == "unknown"

    async def test_sad_all_invalid_mime_types_raises_422_without_calling_s3(
        self,
        service: IngestionPipelineService,
        mock_s3_client: MagicMock,
    ) -> None:
        uploads = [
            UploadUrlRequest(filename="archive.zip", content_type="application/zip"),
            UploadUrlRequest(filename="photo.bmp", content_type="image/bmp"),
        ]

        with pytest.raises(HTTPException) as exc_info:
            await service.bulk_generate_upload_urls(uploads)

        assert exc_info.value.status_code == 422
        mock_s3_client.generate_presigned_url.assert_not_awaited()

    async def test_sad_empty_upload_list_raises_422(
        self,
        service: IngestionPipelineService,
        mock_s3_client: MagicMock,
    ) -> None:
        with pytest.raises(HTTPException) as exc_info:
            await service.bulk_generate_upload_urls([])

        assert exc_info.value.status_code == 422
        mock_s3_client.generate_presigned_url.assert_not_awaited()

    async def test_sad_s3_error_propagates(
        self,
        service: IngestionPipelineService,
        mock_s3_client: MagicMock,
    ) -> None:
        mock_s3_client.generate_presigned_url.side_effect = RuntimeError("S3 offline")
        uploads = [UploadUrlRequest(filename="doc.pdf", content_type="application/pdf")]

        with pytest.raises(RuntimeError, match="S3 offline"):
            await service.bulk_generate_upload_urls(uploads)


# =======================================================
# IngestionPipelineService.bulk_confirm_uploads
# =======================================================


@pytest.mark.anyio
class TestBulkConfirmUploads:
    async def test_happy_confirms_files_persists_and_commits(
        self,
        service: IngestionPipelineService,
        mock_repo: MagicMock,
        mock_db: MagicMock,
        mock_s3_client: MagicMock,
    ) -> None:
        mock_s3_client.head_object.side_effect = [
            {"ContentLength": 2048},
            {"ContentLength": 512},
        ]
        item1 = _confirm_item(filename="report.pdf", file_type="pdf", mime_type="application/pdf")
        item2 = _confirm_item(filename="notes.md", file_type="md", mime_type="text/markdown")
        user_id = uuid4()

        responses = await service.bulk_confirm_uploads([item1, item2], user_id=user_id)

        assert len(responses) == 2
        assert all(isinstance(r, DocumentResponse) for r in responses)
        assert responses[0].filename == "report.pdf"
        assert responses[0].file_size_bytes == 2048
        assert responses[0].status == IngestionStatus.PENDING
        assert responses[1].filename == "notes.md"
        assert responses[1].file_size_bytes == 512
        assert responses[1].status == IngestionStatus.PENDING

        mock_repo.create_documents.assert_awaited_once_with(
            [
                {
                    "source": item1.source,
                    "filename": item1.filename,
                    "file_type": item1.file_type,
                    "mime_type": item1.mime_type,
                    "file_size_bytes": 2048,
                    "storage_key": item1.storage_key,
                },
                {
                    "source": item2.source,
                    "filename": item2.filename,
                    "file_type": item2.file_type,
                    "mime_type": item2.mime_type,
                    "file_size_bytes": 512,
                    "storage_key": item2.storage_key,
                },
            ],
            user_id=user_id,
        )
        mock_db.commit.assert_awaited_once()
        mock_db.rollback.assert_not_awaited()

    async def test_edge_skips_missing_zero_and_oversized_files_and_keeps_exact_max_boundary(
        self,
        service: IngestionPipelineService,
        mock_repo: MagicMock,
        mock_db: MagicMock,
        mock_s3_client: MagicMock,
    ) -> None:
        missing = _confirm_item(filename="missing.pdf")
        empty = _confirm_item(filename="empty.pdf")
        oversized = _confirm_item(filename="huge.pdf")
        at_limit = _confirm_item(filename="exact_max.pdf")
        user_id = uuid4()

        mock_s3_client.head_object.side_effect = [
            _not_found_error(),
            {"ContentLength": 0},
            {"ContentLength": MAX_FILE_SIZE_BYTES + 1},
            {"ContentLength": MAX_FILE_SIZE_BYTES},
        ]

        responses = await service.bulk_confirm_uploads(
            [missing, empty, oversized, at_limit], user_id=user_id
        )

        assert len(responses) == 1
        assert responses[0].filename == "exact_max.pdf"
        assert responses[0].file_size_bytes == MAX_FILE_SIZE_BYTES
        mock_repo.create_documents.assert_awaited_once()
        assert len(mock_repo.create_documents.await_args.args[0]) == 1
        mock_db.commit.assert_awaited_once()
        mock_db.rollback.assert_not_awaited()

    async def test_sad_no_valid_uploaded_files_raises_422_without_db_write(
        self,
        service: IngestionPipelineService,
        mock_repo: MagicMock,
        mock_db: MagicMock,
        mock_s3_client: MagicMock,
    ) -> None:
        mock_s3_client.head_object.side_effect = [
            _not_found_error(),
            {"ContentLength": 0},
        ]

        with pytest.raises(HTTPException) as exc_info:
            await service.bulk_confirm_uploads(
                [_confirm_item(), _confirm_item()], user_id=uuid4()
            )

        assert exc_info.value.status_code == 422
        mock_repo.create_documents.assert_not_awaited()
        mock_db.commit.assert_not_awaited()
        mock_db.rollback.assert_not_awaited()

    async def test_sad_integrity_error_rolls_back_and_raises_409(
        self,
        service: IngestionPipelineService,
        mock_repo: MagicMock,
        mock_db: MagicMock,
        mock_s3_client: MagicMock,
    ) -> None:
        mock_s3_client.head_object.return_value = {"ContentLength": 1024}
        mock_repo.create_documents.side_effect = IntegrityError(
            "INSERT INTO ingestion.documents", {}, Exception("uq_documents_storage_key")
        )
        user_id = uuid4()

        with pytest.raises(HTTPException) as exc_info:
            await service.bulk_confirm_uploads([_confirm_item()], user_id=user_id)

        assert exc_info.value.status_code == 409
        mock_db.rollback.assert_awaited_once()
        mock_db.commit.assert_not_awaited()

    async def test_sad_unexpected_repo_error_rolls_back_and_reraises(
        self,
        service: IngestionPipelineService,
        mock_repo: MagicMock,
        mock_db: MagicMock,
        mock_s3_client: MagicMock,
    ) -> None:
        mock_s3_client.head_object.return_value = {"ContentLength": 1024}
        mock_repo.create_documents.side_effect = RuntimeError("DB connection dropped")
        user_id = uuid4()

        with pytest.raises(RuntimeError, match="DB connection dropped"):
            await service.bulk_confirm_uploads([_confirm_item()], user_id=user_id)

        mock_db.rollback.assert_awaited_once()
        mock_db.commit.assert_not_awaited()

    async def test_sad_commit_error_rolls_back_and_reraises(
        self,
        service: IngestionPipelineService,
        mock_repo: MagicMock,
        mock_db: MagicMock,
        mock_s3_client: MagicMock,
    ) -> None:
        mock_s3_client.head_object.return_value = {"ContentLength": 1024}
        mock_db.commit.side_effect = RuntimeError("commit failed")
        user_id = uuid4()

        with pytest.raises(RuntimeError, match="commit failed"):
            await service.bulk_confirm_uploads([_confirm_item()], user_id=user_id)

        mock_db.commit.assert_awaited_once()
        mock_db.rollback.assert_awaited_once()

    async def test_happy_auto_links_confirmed_uploads_to_conversation_and_folder(
        self,
        service: IngestionPipelineService,
        mock_repo: MagicMock,
        mock_db: MagicMock,
        mock_s3_client: MagicMock,
    ) -> None:
        mock_s3_client.head_object.side_effect = [
            {"ContentLength": 1024},
            {"ContentLength": 2048},
        ]
        mock_repo.verify_conversation_ownership = AsyncMock(return_value=True)
        mock_repo.verify_folder_ownership = AsyncMock(return_value=True)
        mock_repo.link_documents_to_conversations = AsyncMock()
        mock_repo.link_documents_to_folders = AsyncMock()

        user_id = uuid4()
        batch_conv_id = uuid4()
        item_folder_id = uuid4()

        item1 = _confirm_item(filename="hr_policy.pdf")
        item2 = _confirm_item(filename="q4_budget.pdf", folder_id=item_folder_id)

        responses = await service.bulk_confirm_uploads(
            [item1, item2],
            user_id=user_id,
            conversation_id=batch_conv_id,
        )

        assert len(responses) == 2
        mock_repo.verify_conversation_ownership.assert_awaited_once_with(
            conversation_id=batch_conv_id, user_id=user_id
        )
        mock_repo.verify_folder_ownership.assert_awaited_once_with(
            folder_id=item_folder_id, user_id=user_id
        )
        mock_repo.link_documents_to_conversations.assert_awaited_once_with(
            [(batch_conv_id, responses[0].id), (batch_conv_id, responses[1].id)],
            user_id=user_id,
        )
        mock_repo.link_documents_to_folders.assert_awaited_once_with(
            [(item_folder_id, responses[1].id)],
            user_id=user_id,
        )
        mock_db.commit.assert_awaited_once()

    async def test_sad_unowned_conversation_raises_404_before_creating_documents(
        self,
        service: IngestionPipelineService,
        mock_repo: MagicMock,
        mock_db: MagicMock,
        mock_s3_client: MagicMock,
    ) -> None:
        mock_s3_client.head_object.return_value = {"ContentLength": 1024}
        mock_repo.verify_conversation_ownership = AsyncMock(return_value=False)

        with pytest.raises(HTTPException) as exc_info:
            await service.bulk_confirm_uploads(
                [_confirm_item()],
                user_id=uuid4(),
                conversation_id=uuid4(),
            )

        assert exc_info.value.status_code == 404
        mock_repo.create_documents.assert_not_awaited()
        mock_db.commit.assert_not_awaited()

    async def test_sad_unowned_folder_raises_404_before_creating_documents(
        self,
        service: IngestionPipelineService,
        mock_repo: MagicMock,
        mock_db: MagicMock,
        mock_s3_client: MagicMock,
    ) -> None:
        mock_s3_client.head_object.return_value = {"ContentLength": 1024}
        mock_repo.verify_folder_ownership = AsyncMock(return_value=False)

        with pytest.raises(HTTPException) as exc_info:
            await service.bulk_confirm_uploads(
                [_confirm_item(folder_id=uuid4())],
                user_id=uuid4(),
            )

        assert exc_info.value.status_code == 404
        mock_repo.create_documents.assert_not_awaited()
        mock_db.commit.assert_not_awaited()

    async def test_duplicated_repoints_conversation_links_to_existing_document(
        self,
        service: IngestionPipelineService,
        mock_repo: MagicMock,
        mock_db: MagicMock,
    ) -> None:
        user_id = uuid4()
        dup_doc_id = uuid4()
        existing_doc_id = uuid4()
        now = datetime.now(timezone.utc)

        doc_resp = DocumentResponse(
            id=dup_doc_id,
            user_id=user_id,
            source="s3://bucket/hr_policy.pdf",
            filename="hr_policy.pdf",
            file_type="pdf",
            mime_type="application/pdf",
            file_size_bytes=1024,
            storage_key="rag/document/ts/hr_policy.pdf",
            status=IngestionStatus.PENDING,
            created_at=now,
            updated_at=now,
        )
        mock_repo.create_ingested_document = AsyncMock(
            return_value=IngestedDocument(
                id=uuid4(),
                user_id=user_id,
                document_id=dup_doc_id,
                collection_name=f"rem_user_{user_id}",
                content_hash="abc123",
                chunk_count=0,
                error_message=f"Duplicate (exact, 100.0%) of {existing_doc_id}",
                created_at=now,
                updated_at=now,
            )
        )
        mock_repo.update_document_status = AsyncMock(return_value=True)
        mock_repo.repoint_duplicate_document_links = AsyncMock()

        result = await service.duplicated(
            doc=doc_resp,
            collection_name=f"rem_user_{user_id}",
            content_hash="abc123",
            existing_document_id=str(existing_doc_id),
            score=100.0,
            match_type="exact",
            user_id=user_id,
        )

        assert result.dedup.is_duplicate is True
        mock_repo.repoint_duplicate_document_links.assert_awaited_once_with(
            duplicate_doc_id=dup_doc_id,
            existing_doc_id=existing_doc_id,
            user_id=user_id,
        )
        mock_db.commit.assert_awaited_once()


# =======================================================
# IngestionPipelineService.run_ingestion_pipeline (Image Assets)
# =======================================================


def _doc_response(**overrides) -> DocumentResponse:
    now = datetime.now(timezone.utc)
    key = overrides.pop(
        "storage_key",
        f"rag/document/20261206T120000_{uuid4().hex[:8]}/paper.pdf",
    )
    data = {
        "id": uuid4(),
        "user_id": uuid4(),
        "source": f"s3://{settings.S3_BUCKET_NAME}/{key}",
        "filename": "paper.pdf",
        "file_type": "pdf",
        "mime_type": "application/pdf",
        "file_size_bytes": 4096,
        "storage_key": key,
        "status": IngestionStatus.PENDING,
        "created_at": now,
        "updated_at": now,
    }
    data.update(overrides)
    return DocumentResponse(**data)


def _hydrated_ingested(payload: dict, user_id: UUID | None = None) -> IngestedDocument:
    now = datetime.now(timezone.utc)
    return IngestedDocument(
        id=uuid4(),
        user_id=user_id or payload.get("user_id"),
        document_id=payload["document_id"],
        collection_name=payload["collection_name"],
        content_hash=payload["content_hash"],
        chunking_strategy=payload.get("chunking_strategy"),
        pdf_triage=payload.get("pdf_triage"),
        embedding_model=payload.get("embedding_model"),
        chunk_count=payload.get("chunk_count"),
        error_message=payload.get("error_message"),
        ingested_at=payload.get("ingested_at"),
        created_at=now,
        updated_at=now,
    )


@pytest.mark.anyio
class TestRunIngestionPipelineImageAssets:
    async def test_happy_uploads_image_assets_to_s3_sets_asset_key_before_upsert_and_persists_rows(
        self,
        service: IngestionPipelineService,
        mock_repo: MagicMock,
        mock_db: MagicMock,
        mock_s3_client: MagicMock,
        tmp_path: Path,
    ) -> None:
        doc = _doc_response()
        user_id = doc.user_id
        pdf_bytes = b"%PDF-1.4 mock"
        content_hash = hashlib.sha256(pdf_bytes).hexdigest()

        mock_body = MagicMock()
        mock_body.read = AsyncMock(return_value=pdf_bytes)
        mock_s3_client.get_object = AsyncMock(
            return_value={"Body": mock_body, "ContentType": "application/pdf"}
        )

        text_chunk = DocumentChunk(
            id=uuid4(),
            document_id=doc.id,
            type="text",
            embed_text="Intro\nBody paragraph",
            content="Body paragraph",
            metadata=DocumentMetadata(
                source=doc.source,
                page=1,
                path="Intro",
                content_hash=content_hash,
            ),
        )
        img_chunk = DocumentChunk(
            id=uuid4(),
            document_id=doc.id,
            type="image",
            embed_text="Fig. 8 heatmap description",
            content="Fig. 8 heatmap description",
            metadata=DocumentMetadata(
                source=doc.source,
                page=7,
                path="Analysis",
                content_hash=content_hash,
            ),
            asset_metadata=AssetMetadata(
                bbox=[320, 738, 571, 541],
                asset_id="paper_aaaaaaaaaaaa_001",
                asset_key=None,
            ),
        )
        pil_img = Image.new("RGB", (240, 180), color=(30, 120, 200))

        seen_temp_paths: list[Path] = []

        def _capture_triage(path: Path) -> PDFTriage:
            assert path.exists()
            assert path.suffix == ".pdf"
            assert path.read_bytes() == pdf_bytes
            seen_temp_paths.append(path)
            return PDFTriage.DOCLING_IMAGE_ONLY

        tabular_meta = TabularTableMeta(
            chunk_id=text_chunk.id,
            sheet_name="Transactions",
            table_title="Transactions",
            duckdb_table_name="paper__transactions__aaaaaaaaaaaa",
            row_count=220,
            column_count=11,
            columns_schema=[
                {
                    "name": "transaction_id",
                    "original_name": "transaction_id",
                    "dtype": "object",
                    "nullable": False,
                }
            ],
            relationships_meta={
                "customer_id": {
                    "references_table": "paper__customers__aaaaaaaaaaaa",
                    "references_sheet": "Customers",
                    "references_column": "customer_id",
                }
            },
        )

        fake_chunker = MagicMock()
        fake_chunker.pdf_triage.side_effect = _capture_triage
        fake_chunker.factory_chunker.return_value = ChunkResult(
            chunks=[text_chunk, img_chunk],
            image_assets=[(img_chunk, pil_img)],
            tabular_tables=[tabular_meta],
        )

        # Capture asset_key at the exact moment vector_store.upsert is invoked
        captured_upsert_keys: dict = {}

        async def _fake_upsert(embedded_chunks: list[EmbeddedChunk]) -> None:
            for emb in embedded_chunks:
                if emb.chunk.type == "image" and emb.chunk.asset_metadata is not None:
                    captured_upsert_keys[emb.chunk.id] = emb.chunk.asset_metadata.asset_key

        expected_collection = settings.user_collection_name(user_id)
        fake_vector_store = MagicMock()
        fake_vector_store.collection_name = expected_collection
        fake_vector_store.upsert = AsyncMock(side_effect=_fake_upsert)

        service._chunker = fake_chunker
        service.loader.temp_dir = tmp_path
        service.vector_store_for = MagicMock(return_value=fake_vector_store)  # type: ignore[method-assign]
        service.embedder = AsyncMock(
            side_effect=lambda chunks: [
                EmbeddedChunk(chunk=c, vectors=[0.1, 0.2, 0.3]) for c in chunks
            ]
        )
        service.embedder.model_name = "test-embedder"
        service.dedup.deduplicate = AsyncMock(
            return_value=DedupResult(is_duplicate=False, content_hash=content_hash)
        )
        mock_repo.compare_hash_content = AsyncMock(return_value=None)
        mock_repo.update_document_status = AsyncMock(return_value=True)
        mock_repo.create_ingested_document = AsyncMock(side_effect=_hydrated_ingested)
        mock_repo.create_chunk_assets = AsyncMock(return_value=[])
        mock_repo.create_tabular_tables = AsyncMock(return_value=[])

        response = await service.run_ingestion_pipeline([doc], user_id=user_id)

        # Direct S3 streaming: no presigned download URL round-trip and temp file is cleaned up
        mock_s3_client.generate_presigned_url.assert_not_awaited()
        mock_s3_client.get_object.assert_awaited_once_with(
            Bucket=settings.S3_BUCKET_NAME,
            Key=doc.storage_key,
        )
        assert len(seen_temp_paths) == 1
        assert not seen_temp_paths[0].exists()

        expected_storage_key = f"rag/assets/{doc.id}/paper_aaaaaaaaaaaa_001.png"
        expected_asset_uri = f"s3://{settings.S3_BUCKET_NAME}/{expected_storage_key}"

        assert response.collection_name == expected_collection
        assert response.succeeded == 1
        assert response.failed == 0
        assert response.skipped_duplicates == 0

        # Isolation checks: hash lookup, Stage 2 dedup, chunk metadata, and vector upsert all target user collection
        mock_repo.compare_hash_content.assert_awaited_once_with(
            content_hash=content_hash,
            collection_name=expected_collection,
        )
        service.dedup.deduplicate.assert_awaited_once()
        assert service.dedup.deduplicate.await_args.kwargs["collection_name"] == expected_collection
        service.vector_store_for.assert_called_once_with(expected_collection)
        assert text_chunk.metadata.user_id == user_id
        assert img_chunk.metadata.user_id == user_id

        # S3 put_object received valid PNG bytes with exact key and content type
        mock_s3_client.put_object.assert_awaited_once()
        put_kwargs = mock_s3_client.put_object.await_args.kwargs
        assert put_kwargs["Bucket"] == settings.S3_BUCKET_NAME
        assert put_kwargs["Key"] == expected_storage_key
        assert put_kwargs["ContentType"] == "image/png"
        with Image.open(BytesIO(put_kwargs["Body"])) as uploaded_img:
            assert uploaded_img.format == "PNG"
            assert uploaded_img.size == (240, 180)

        # Vector store upsert saw the populated S3 asset_key
        fake_vector_store.upsert.assert_awaited_once()
        assert captured_upsert_keys == {img_chunk.id: expected_asset_uri}
        assert img_chunk.asset_metadata.asset_key == expected_asset_uri

        # ChunkAsset row persisted in Postgres with full metadata
        mock_repo.create_chunk_assets.assert_awaited_once()
        asset_rows = mock_repo.create_chunk_assets.await_args.args[0]
        assert len(asset_rows) == 1
        assert asset_rows[0] == {
            "document_id": doc.id,
            "chunk_id": img_chunk.id,
            "asset_id": "paper_aaaaaaaaaaaa_001",
            "asset_type": AssetType.IMAGE,
            "storage_bucket": settings.S3_BUCKET_NAME,
            "storage_key": expected_storage_key,
            "mime_type": "image/png",
            "file_size_bytes": len(put_kwargs["Body"]),
            "width": 240,
            "height": 180,
            "page": 7,
            "bbox": [320, 738, 571, 541],
            "vlm_description": "Fig. 8 heatmap description",
            "vlm_model": settings.MAIN_LLM_MODEL_NAME,
        }

        # TabularTable row persisted in Postgres with document_id attached
        mock_repo.create_tabular_tables.assert_awaited_once()
        tabular_rows = mock_repo.create_tabular_tables.await_args.args[0]
        assert len(tabular_rows) == 1
        assert tabular_rows[0] == {
            "document_id": doc.id,
            "chunk_id": text_chunk.id,
            "sheet_name": "Transactions",
            "table_title": "Transactions",
            "duckdb_table_name": "paper__transactions__aaaaaaaaaaaa",
            "row_count": 220,
            "column_count": 11,
            "columns_schema": tabular_meta.columns_schema,
            "relationships_meta": tabular_meta.relationships_meta,
        }

    async def test_edge_duplicate_document_skips_s3_image_upload_and_asset_persistence(
        self,
        service: IngestionPipelineService,
        mock_repo: MagicMock,
        mock_s3_client: MagicMock,
        tmp_path: Path,
    ) -> None:
        doc = _doc_response()
        user_id = doc.user_id
        dup_bytes = b"%PDF-1.4 dup"
        content_hash = hashlib.sha256(dup_bytes).hexdigest()

        mock_body = MagicMock()
        mock_body.read = AsyncMock(return_value=dup_bytes)
        mock_s3_client.get_object = AsyncMock(
            return_value={"Body": mock_body, "ContentType": "application/pdf"}
        )

        img_chunk = DocumentChunk(
            id=uuid4(),
            document_id=doc.id,
            type="image",
            embed_text="Duplicate figure",
            content="Duplicate figure",
            metadata=DocumentMetadata(
                source=doc.source,
                page=1,
                content_hash=content_hash,
            ),
            asset_metadata=AssetMetadata(
                bbox=[0, 0, 100, 100],
                asset_id="dup_bbbbbbbbbbbb_001",
                asset_key=None,
            ),
        )
        pil_img = Image.new("CMYK", (150, 120))

        fake_chunker = MagicMock()
        fake_chunker.pdf_triage.return_value = PDFTriage.DOCLING_IMAGE_ONLY
        fake_chunker.factory_chunker.return_value = ChunkResult(
            chunks=[img_chunk],
            image_assets=[(img_chunk, pil_img)],
            tabular_tables=[
                TabularTableMeta(
                    chunk_id=img_chunk.id,
                    sheet_name="DupSheet",
                    table_title="DupTable",
                    duckdb_table_name="dup__dupsheet__bbbbbbbbbbbb",
                    row_count=5,
                    column_count=2,
                )
            ],
        )

        expected_collection = settings.user_collection_name(user_id)
        fake_vector_store = MagicMock()
        fake_vector_store.collection_name = expected_collection
        fake_vector_store.upsert = AsyncMock()

        service._chunker = fake_chunker
        service.loader.temp_dir = tmp_path
        service.vector_store_for = MagicMock(return_value=fake_vector_store)  # type: ignore[method-assign]
        service.embedder = AsyncMock(
            return_value=[EmbeddedChunk(chunk=img_chunk, vectors=[0.1, 0.2])]
        )
        service.embedder.model_name = "test-embedder"
        service.dedup.deduplicate = AsyncMock(
            return_value=DedupResult(
                is_duplicate=True,
                match_type="near",
                score=88.5,
                existing_document_id="existing-doc-id",
                content_hash=content_hash,
            )
        )
        mock_repo.compare_hash_content = AsyncMock(return_value=None)
        mock_repo.update_document_status = AsyncMock(return_value=True)
        mock_repo.create_ingested_document = AsyncMock(side_effect=_hydrated_ingested)
        mock_repo.create_chunk_assets = AsyncMock(return_value=[])
        mock_repo.create_tabular_tables = AsyncMock(return_value=[])

        response = await service.run_ingestion_pipeline([doc], user_id=user_id)

        assert response.collection_name == expected_collection
        assert response.skipped_duplicates == 1
        assert response.succeeded == 0
        service.dedup.deduplicate.assert_awaited_once()
        assert service.dedup.deduplicate.await_args.kwargs["collection_name"] == expected_collection
        service.vector_store_for.assert_not_called()
        mock_s3_client.put_object.assert_not_awaited()
        fake_vector_store.upsert.assert_not_awaited()
        mock_repo.create_chunk_assets.assert_not_awaited()
        mock_repo.create_tabular_tables.assert_not_awaited()

    async def test_edge_encode_image_png_converts_cmyk_to_rgb(
        self, service: IngestionPipelineService
    ) -> None:
        cmyk_img = Image.new("CMYK", (120, 100), color=(10, 20, 30, 0))
        png_bytes = service._encode_image_png(cmyk_img)
        with Image.open(BytesIO(png_bytes)) as decoded:
            assert decoded.format == "PNG"
            assert decoded.mode == "RGB"
            assert decoded.size == (120, 100)

    async def test_happy_early_exact_hash_match_skips_chunking_and_embedding(
        self,
        service: IngestionPipelineService,
        mock_repo: MagicMock,
        mock_s3_client: MagicMock,
        tmp_path: Path,
    ) -> None:
        user_id = uuid4()
        doc1 = _doc_response(filename="dup1.pdf", user_id=user_id)
        doc2 = _doc_response(filename="dup2.pdf", user_id=user_id)
        existing_id = uuid4()
        expected_collection = settings.user_collection_name(user_id)
        dup_bytes = b"%PDF-1.4 dup"
        mock_body = MagicMock()
        mock_body.read = AsyncMock(return_value=dup_bytes)
        mock_s3_client.get_object = AsyncMock(
            return_value={"Body": mock_body, "ContentType": "application/pdf"}
        )

        fake_chunker = MagicMock()
        fake_vector_store = MagicMock()
        fake_vector_store.collection_name = expected_collection
        fake_vector_store.upsert = AsyncMock()

        service._chunker = fake_chunker
        service.loader.temp_dir = tmp_path
        service.vector_store_for = MagicMock(return_value=fake_vector_store)  # type: ignore[method-assign]
        service.embedder = AsyncMock()
        service.embedder.model_name = "test-embedder"
        service.dedup.deduplicate = AsyncMock()

        mock_repo.compare_hash_content = AsyncMock(return_value=existing_id)
        mock_repo.update_document_status = AsyncMock(return_value=True)
        mock_repo.create_ingested_document = AsyncMock(side_effect=_hydrated_ingested)

        response = await service.run_ingestion_pipeline([doc1, doc2], user_id=user_id)

        assert response.collection_name == expected_collection
        assert response.skipped_duplicates == 2
        assert response.succeeded == 0
        assert response.failed == 0
        assert response.results[0].dedup.match_type == "exact"
        assert response.results[0].dedup.score == 100.0
        assert response.results[0].dedup.existing_document_id == str(existing_id)
        fake_chunker.factory_chunker.assert_not_called()
        service.embedder.assert_not_awaited()
        service.dedup.deduplicate.assert_not_awaited()
        service.vector_store_for.assert_not_called()
        mock_s3_client.put_object.assert_not_awaited()
        fake_vector_store.upsert.assert_not_awaited()

    async def test_sad_missing_user_id_raises_value_error(
        self,
        service: IngestionPipelineService,
    ) -> None:
        doc = _doc_response()
        with pytest.raises(ValueError, match="user_id is required"):
            await service.run_ingestion_pipeline([doc], user_id=None)

    async def test_sad_mismatched_document_user_id_blocks_cross_tenant_ingestion(
        self,
        service: IngestionPipelineService,
    ) -> None:
        owner_a = uuid4()
        owner_b = uuid4()
        doc = _doc_response(user_id=owner_a)
        with pytest.raises(ValueError, match="cannot ingest into user"):
            await service.run_ingestion_pipeline([doc], user_id=owner_b)

    async def test_sad_failure_persists_failed_ingested_document_with_user_id(
        self,
        service: IngestionPipelineService,
        mock_repo: MagicMock,
        mock_s3_client: MagicMock,
        tmp_path: Path,
    ) -> None:
        user_id = uuid4()
        doc = _doc_response(user_id=user_id)
        broken_bytes = b"%PDF-1.4 broken"
        mock_body = MagicMock()
        mock_body.read = AsyncMock(return_value=broken_bytes)
        mock_s3_client.get_object = AsyncMock(
            return_value={"Body": mock_body, "ContentType": "application/pdf"}
        )

        seen_temp_paths: list[Path] = []

        def _fail_triage(path: Path) -> PDFTriage:
            seen_temp_paths.append(path)
            raise RuntimeError("PDF corrupted")

        fake_chunker = MagicMock()
        fake_chunker.pdf_triage.side_effect = _fail_triage

        service._chunker = fake_chunker
        service.loader.temp_dir = tmp_path
        service.embedder = AsyncMock()
        service.embedder.model_name = "test-embedder"
        mock_repo.compare_hash_content = AsyncMock(return_value=None)
        mock_repo.update_document_status = AsyncMock(return_value=True)
        mock_repo.create_ingested_document = AsyncMock(side_effect=_hydrated_ingested)

        response = await service.run_ingestion_pipeline([doc], user_id=user_id)

        assert response.failed == 1
        assert response.succeeded == 0
        assert len(seen_temp_paths) == 1
        assert not seen_temp_paths[0].exists()
        mock_repo.create_ingested_document.assert_awaited_once()
        assert mock_repo.create_ingested_document.await_args.kwargs["user_id"] == user_id
        assert (
            mock_repo.create_ingested_document.await_args.args[0]["collection_name"]
            == settings.user_collection_name(user_id)
        )

    async def test_edge_non_s3_document_without_storage_key_uses_file_loader(
        self,
        service: IngestionPipelineService,
        mock_repo: MagicMock,
        mock_s3_client: MagicMock,
        tmp_path: Path,
    ) -> None:
        user_id = uuid4()
        local_txt = tmp_path / "notes.txt"
        local_txt.write_text("hello world", encoding="utf-8")
        doc = _doc_response(
            user_id=user_id,
            source=str(local_txt),
            filename="notes.txt",
            file_type="txt",
            mime_type="text/plain",
            storage_key=None,
        )
        existing_id = uuid4()

        mock_repo.compare_hash_content = AsyncMock(return_value=existing_id)
        mock_repo.update_document_status = AsyncMock(return_value=True)
        mock_repo.create_ingested_document = AsyncMock(side_effect=_hydrated_ingested)
        service.embedder = AsyncMock()
        service.embedder.model_name = "test-embedder"

        response = await service.run_ingestion_pipeline([doc], user_id=user_id)

        assert response.skipped_duplicates == 1
        mock_s3_client.get_object.assert_not_awaited()
        mock_s3_client.generate_presigned_url.assert_not_awaited()
        assert local_txt.exists()
