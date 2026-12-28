from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from docling.datamodel.base_models import InputFormat
from PIL import Image

from core.settings import settings
from modules.mcp_server.resources.image_vision.schema import InspectImageResponse
from modules.rag.chunkings.base import ImageTask
from modules.rag.chunkings.factory_chunker import FactoryChunker
import modules.rag.chunkings.factory_chunker as fc_mod
from modules.rag.chunkings.pdf_chunker import PDFChunker, _FallbackDoclingTokenizer
import modules.rag.chunkings.pdf_chunker as pdf_mod
from modules.rag.chunkings.schema import DocumentChunk, DocumentMetadata
from modules.rag.chunkings.semantic_embedding import (
    OpenAICompatibleEmbedding,
    build_semantic_embedding,
)
import modules.rag.chunkings.semantic_embedding as sem_mod
from modules.rag.retriever.asset_hydrator import AssetHydrator
from modules.router.personal_chat.schema import SingleStepResponse, SnapshotResponse
from modules.router.personal_chat.snapshot import SnapshotRouter
from utils.tokenizer import FallbackTokenizer


class TestFactoryChunkerLazyLoadingAndSemanticBackend:
    def test_factory_init_does_not_eagerly_create_pdf_or_semantic_chunkers(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pdf_calls: list[dict] = []
        semantic_calls = 0

        def _track_pdf(**kwargs):
            pdf_calls.append(kwargs)
            return MagicMock(spec=PDFChunker)

        def _track_semantic():
            nonlocal semantic_calls
            semantic_calls += 1
            return None

        monkeypatch.setattr(fc_mod, "PDFChunker", _track_pdf)
        monkeypatch.setattr(fc_mod, "build_semantic_embedding", _track_semantic)

        factory = FactoryChunker(max_tokens=256, merge_peers=False)

        assert pdf_calls == []
        assert semantic_calls == 0
        assert factory._docling_image_table is None
        assert factory._docling_image_only is None
        assert factory._docling_table_only is None
        assert factory._docling_layout_only is None
        assert factory._txt_chunker is None

        # Accessing a single Docling variant instantiates ONLY that variant and caches it
        table_chunker = factory.docling_table_only
        assert factory.docling_table_only is table_chunker
        assert len(pdf_calls) == 1
        assert pdf_calls[0]["do_ocr"] is False
        assert pdf_calls[0]["do_tbl_structure"] is True
        assert pdf_calls[0]["max_tokens"] == 256
        assert pdf_calls[0]["merge_peers"] is False
        assert factory._docling_image_table is None
        assert factory._docling_image_only is None
        assert factory._docling_layout_only is None

        # Accessing txt_chunker triggers semantic embedding lookup once and caches it
        txt = factory.txt_chunker
        assert factory.txt_chunker is txt
        assert semantic_calls == 1

    def test_semantic_chunking_backend_disabled_returns_none(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings, "SEMANTIC_CHUNKING_BACKEND", "disabled")
        assert build_semantic_embedding() is None

        factory = FactoryChunker()
        assert factory.txt_chunker.semantic_chunker is None

    def test_semantic_chunking_backend_openai_compatible_builds_adapter(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings, "SEMANTIC_CHUNKING_BACKEND", "openai_compatible")
        monkeypatch.setattr(settings, "EMBEDDING_MODEL_NAME", "nomic-embed-text")
        monkeypatch.setattr(settings, "EMBEDDING_DIMENSIONS", 768)
        monkeypatch.setattr(settings, "EMBEDDING_SEND_DIMENSIONS", False)

        emb = build_semantic_embedding()
        assert isinstance(emb, OpenAICompatibleEmbedding)
        assert emb.model_name == "nomic-embed-text"
        assert emb.dimensions == 768
        assert emb.send_dimensions is False

    def test_semantic_chunking_backend_huggingface_uses_configured_model_and_device(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        recorded: list[dict] = []

        class _FakeHFEmbedding:
            def __init__(self, **kwargs):
                recorded.append(kwargs)

        import llama_index.embeddings.huggingface as hf_mod

        monkeypatch.setattr(hf_mod, "HuggingFaceEmbedding", _FakeHFEmbedding)
        monkeypatch.setattr(settings, "SEMANTIC_CHUNKING_BACKEND", "huggingface")
        monkeypatch.setattr(settings, "SEMANTIC_CHUNKING_MODEL", "/models/bge-local")
        monkeypatch.setattr(settings, "SEMANTIC_CHUNKING_DEVICE", "cuda")

        emb = build_semantic_embedding()
        assert isinstance(emb, _FakeHFEmbedding)
        assert recorded == [{"model_name": "/models/bge-local", "device": "cuda"}]


@pytest.mark.anyio
class TestOpenAICompatibleEmbedding:
    async def test_embeds_batches_sorts_by_index_and_closes_client(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_client = MagicMock()
        fake_client.close = AsyncMock(return_value=None)
        fake_client.embeddings.create = AsyncMock(
            return_value=SimpleNamespace(
                data=[
                    SimpleNamespace(index=1, embedding=[0.2, 0.3]),
                    SimpleNamespace(index=0, embedding=[0.9, 0.1]),
                ]
            )
        )
        monkeypatch.setattr(sem_mod, "create_embedder_client", lambda: fake_client)
        monkeypatch.setattr(settings, "EMBEDDING_DIMENSIONS", None)
        monkeypatch.setattr(settings, "EMBEDDING_SEND_DIMENSIONS", False)

        adapter = OpenAICompatibleEmbedding(model_name="nomic-embed-text")
        vectors = await adapter._aget_text_embeddings(["first", "second"])

        assert vectors == [[0.9, 0.1], [0.2, 0.3]]
        fake_client.embeddings.create.assert_awaited_once_with(
            input=["first", "second"],
            encoding_format="float",
            model="nomic-embed-text",
        )
        fake_client.close.assert_awaited_once()

    async def test_preserves_order_when_provider_omits_index(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_client = MagicMock()
        fake_client.close = AsyncMock(return_value=None)
        fake_client.embeddings.create = AsyncMock(
            return_value=SimpleNamespace(
                data=[
                    SimpleNamespace(index=None, embedding=[0.1, 0.2]),
                    SimpleNamespace(index=None, embedding=[0.3, 0.4]),
                ]
            )
        )
        monkeypatch.setattr(sem_mod, "create_embedder_client", lambda: fake_client)
        monkeypatch.setattr(settings, "EMBEDDING_DIMENSIONS", None)
        monkeypatch.setattr(settings, "EMBEDDING_SEND_DIMENSIONS", False)

        adapter = OpenAICompatibleEmbedding(model_name="gemini-embedding-2-preview")
        vectors = await adapter._aget_text_embeddings(["first", "second"])

        assert vectors == [[0.1, 0.2], [0.3, 0.4]]
        fake_client.close.assert_awaited_once()


class TestPDFChunkerDoclingConfigAndOfflineTokenizer:
    def test_docling_artifacts_path_and_ocr_disable_forwarded_to_pipeline_options(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        artifacts_dir = tmp_path / "docling-models"
        monkeypatch.setattr(settings, "DOCLING_ARTIFACTS_PATH", str(artifacts_dir))
        monkeypatch.setattr(settings, "DOCLING_OCR_ENABLED", False)

        chunker = PDFChunker("sample.pdf", do_ocr=True, do_tbl_structure=True)
        opts = chunker.converter.format_to_options[InputFormat.PDF].pipeline_options

        assert opts.artifacts_path == artifacts_dir
        assert opts.do_ocr is False
        assert opts.do_table_structure is True

    def test_empty_docling_artifacts_dir_is_omitted_for_auto_download(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        empty_dir = tmp_path / "empty-docling"
        empty_dir.mkdir()
        monkeypatch.setattr(settings, "DOCLING_ARTIFACTS_PATH", str(empty_dir))

        chunker = PDFChunker("sample.pdf")
        opts = chunker.converter.format_to_options[InputFormat.PDF].pipeline_options

        assert opts.artifacts_path is None

    def test_blank_docling_env_clears_docling_dot_path_for_auto_download(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import os
        from docling.datamodel.settings import settings as docling_settings

        monkeypatch.setenv("DOCLING_ARTIFACTS_PATH", "")
        monkeypatch.setattr(settings, "DOCLING_ARTIFACTS_PATH", None)
        monkeypatch.setattr(docling_settings, "artifacts_path", Path("."))

        chunker = PDFChunker("sample.pdf")
        opts = chunker.converter.format_to_options[InputFormat.PDF].pipeline_options

        assert opts.artifacts_path is None
        assert docling_settings.artifacts_path is None
        assert "DOCLING_ARTIFACTS_PATH" not in os.environ

    def test_pdf_chunker_supports_offline_fallback_tokenizer(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            pdf_mod, "get_tokenizer", lambda _enc=None: FallbackTokenizer("cl100k_base")
        )

        chunker = PDFChunker("sample.pdf", max_tokens=256)
        docling_tok = chunker.node_parser.chunker.tokenizer
        assert isinstance(docling_tok, _FallbackDoclingTokenizer)
        assert docling_tok.get_max_tokens() == 256
        assert docling_tok.count_tokens("Offline air-gapped PDF chunking test.") > 0


@pytest.mark.anyio
class TestDynamicRuntimeSettingsResolution:
    async def test_schemas_and_services_resolve_settings_dynamically_after_import(
        self, monkeypatch: pytest.MonkeyPatch, mock_model_client: MagicMock
    ) -> None:
        monkeypatch.setattr(settings, "MAIN_LLM_MODEL_NAME", "runtime-multimodal-v2")
        monkeypatch.setattr(settings, "EXPIRES_IN", 999)

        assert SnapshotResponse(latency_ms=1.0).model_name == "runtime-multimodal-v2"
        assert (
            SingleStepResponse(model_answer="ok", latency_ms=1.0).model_name
            == "runtime-multimodal-v2"
        )
        assert (
            InspectImageResponse(
                asset_key="s3://b/k.png", question="q", analysis="a"
            ).model_name
            == "runtime-multimodal-v2"
        )
        assert AssetHydrator().url_expires_in == 999
        assert SnapshotRouter(client=mock_model_client).model_name == "runtime-multimodal-v2"

        # BaseChunker.describe_image_chunks resolves unified MAIN_LLM_MODEL_NAME at call time
        chunker = FactoryChunker().md_chunker
        img_chunk = DocumentChunk(
            id=uuid4(),
            document_id=uuid4(),
            type="image",
            content="Caption",
            metadata=DocumentMetadata(source="doc.pdf", page=1),
        )
        task = ImageTask(
            chunk=img_chunk,
            image=Image.new("RGB", (150, 150), color=(255, 0, 0)),
        )
        await chunker.describe_image_chunks([task], vlm_client=mock_model_client)
        assert (
            mock_model_client.chat.completions.create.await_args.kwargs["model"]
            == "runtime-multimodal-v2"
        )
