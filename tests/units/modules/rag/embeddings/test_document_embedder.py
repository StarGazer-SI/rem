import asyncio
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import httpx
import pytest
from openai import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    RateLimitError,
)
from tenacity import wait_none

import modules.rag.embeddings.document_embedder as embedder_mod
from modules.rag.chunkings.schema import DocumentChunk, DocumentMetadata
from core.settings import settings
from modules.rag.embeddings.document_embedder import DocumentEmbedder
from modules.rag.embeddings.schema import EmbeddedChunk


# ---------------------------------------------------------------------------
# Helpers & Fixtures
# ---------------------------------------------------------------------------


def make_chunk(
    content: str | None = "Sample content",
    embed_text: str | None = "Sample embed text",
    chunk_type: str = "text",
) -> DocumentChunk:
    return DocumentChunk(
        id=uuid4(),
        document_id=uuid4(),
        type=chunk_type,
        embed_text=embed_text,
        content=content,
        metadata=DocumentMetadata(source="docs/sample.md", page=1),
    )


def make_embed_response(vectors: list[list[float]], indices: list[int] | None = None) -> MagicMock:
    idx_list = indices if indices is not None else list(range(len(vectors)))
    items = [MagicMock(index=i, embedding=vec) for i, vec in zip(idx_list, vectors)]
    return MagicMock(data=items)


@pytest.fixture
def patched_embedder_model(mock_embedder_model: MagicMock, monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Use mock_embedder_model via get_embedder_client() and disable retry sleep."""
    monkeypatch.setattr(DocumentEmbedder._embed.retry, "wait", wait_none())
    return mock_embedder_model


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------


def test_init_defaults_and_custom_params(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "EMBEDDING_DIMENSIONS", None)
    monkeypatch.setattr(settings, "EMBEDDING_SEND_DIMENSIONS", False)
    default = DocumentEmbedder()
    assert default.model_name == settings.EMBEDDING_MODEL_NAME
    assert default.dimensions is None
    assert default.send_dimensions is False
    assert default.max_concurrency == 5
    assert default.batch_size == 32

    # Runtime settings changes are picked up dynamically (no import-time binding)
    monkeypatch.setattr(settings, "EMBEDDING_MODEL_NAME", "nomic-embed-text")
    monkeypatch.setattr(settings, "EMBEDDING_DIMENSIONS", 768)
    monkeypatch.setattr(settings, "EMBEDDING_SEND_DIMENSIONS", True)
    from_settings = DocumentEmbedder()
    assert from_settings.model_name == "nomic-embed-text"
    assert from_settings.dimensions == 768
    assert from_settings.send_dimensions is True

    custom = DocumentEmbedder(
        model_name="custom/embed-model",
        dimensions=1536,
        max_concurrency=3,
        batch_size=8,
    )
    assert custom.model_name == "custom/embed-model"
    assert custom.dimensions == 1536
    assert custom.send_dimensions is True
    assert custom.max_concurrency == 3
    assert custom.batch_size == 8


# ---------------------------------------------------------------------------
# _embed: Ordering, Retries, and Sad Paths
# ---------------------------------------------------------------------------


@pytest.mark.anyio
class TestDocumentEmbedderInternalEmbed:
    async def test_happy_embed_calls_client_with_expected_kwargs(
        self, patched_embedder_model: MagicMock
    ) -> None:
        patched_embedder_model.embeddings.create.return_value = make_embed_response(
            [[0.1, 0.2], [0.3, 0.4]]
        )
        embedder = DocumentEmbedder(model_name="test-embed", dimensions=2)

        vectors = await embedder._embed(["first", "second"])

        assert vectors == [[0.1, 0.2], [0.3, 0.4]]
        assert embedder.detected_dimensions == 2
        patched_embedder_model.embeddings.create.assert_awaited_once_with(
            input=["first", "second"],
            encoding_format="float",
            dimensions=2,
            model="test-embed",
        )

    async def test_happy_embed_omits_dimensions_by_default_and_detects_length(
        self, patched_embedder_model: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings, "EMBEDDING_DIMENSIONS", None)
        monkeypatch.setattr(settings, "EMBEDDING_SEND_DIMENSIONS", False)
        patched_embedder_model.embeddings.create.return_value = make_embed_response(
            [[0.1, 0.2, 0.3]]
        )
        embedder = DocumentEmbedder(model_name="nomic-embed-text")

        vectors = await embedder._embed(["hello"])

        assert vectors == [[0.1, 0.2, 0.3]]
        assert embedder.detected_dimensions == 3
        patched_embedder_model.embeddings.create.assert_awaited_once_with(
            input=["hello"],
            encoding_format="float",
            model="nomic-embed-text",
        )

    async def test_edge_configured_dimensions_without_send_validates_returned_length(
        self, patched_embedder_model: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings, "EMBEDDING_DIMENSIONS", 4)
        monkeypatch.setattr(settings, "EMBEDDING_SEND_DIMENSIONS", False)
        patched_embedder_model.embeddings.create.return_value = make_embed_response(
            [[0.1, 0.2]]
        )
        embedder = DocumentEmbedder(model_name="fixed-dim-model")

        with pytest.raises(ValueError, match="Embedding dimension mismatch"):
            await embedder._embed(["mismatch"])
        assert "dimensions" not in patched_embedder_model.embeddings.create.await_args.kwargs

    async def test_edge_embed_sorts_out_of_order_response_by_index(
        self, patched_embedder_model: MagicMock
    ) -> None:
        # Provider returns items out of order (2, 0, 1)
        patched_embedder_model.embeddings.create.return_value = make_embed_response(
            vectors=[[2.0], [0.0], [1.0]],
            indices=[2, 0, 1],
        )
        embedder = DocumentEmbedder(dimensions=1)

        vectors = await embedder._embed(["a", "b", "c"])

        assert vectors == [[0.0], [1.0], [2.0]]

    async def test_edge_embed_preserves_order_when_provider_omits_index(
        self, patched_embedder_model: MagicMock
    ) -> None:
        # OpenAI-compatible providers such as Gemini may omit item.index (None)
        patched_embedder_model.embeddings.create.return_value = make_embed_response(
            vectors=[[1.0, 2.0], [3.0, 4.0]],
            indices=[None, None],
        )
        embedder = DocumentEmbedder(dimensions=2)

        vectors = await embedder._embed(["a", "b"])

        assert vectors == [[1.0, 2.0], [3.0, 4.0]]

    @pytest.mark.parametrize(
        "transient_exc",
        [
            APIConnectionError(request=httpx.Request("POST", "https://embed.test/v1/embeddings")),
            APITimeoutError(request=httpx.Request("POST", "https://embed.test/v1/embeddings")),
            RateLimitError(
                message="Rate limit",
                response=httpx.Response(
                    429, request=httpx.Request("POST", "https://embed.test/v1/embeddings")
                ),
                body=None,
            ),
        ],
    )
    async def test_happy_embed_retries_transient_errors_and_recovers(
        self, patched_embedder_model: MagicMock, transient_exc: Exception
    ) -> None:
        patched_embedder_model.embeddings.create.side_effect = [
            transient_exc,
            transient_exc,
            make_embed_response([[0.9, 0.8]]),
        ]
        embedder = DocumentEmbedder(dimensions=2)

        vectors = await embedder._embed(["recover me"])

        assert vectors == [[0.9, 0.8]]
        assert patched_embedder_model.embeddings.create.await_count == 3

    @pytest.mark.parametrize(
        "transient_exc",
        [
            APIConnectionError(request=httpx.Request("POST", "https://embed.test/v1/embeddings")),
            APITimeoutError(request=httpx.Request("POST", "https://embed.test/v1/embeddings")),
            RateLimitError(
                message="Rate limit",
                response=httpx.Response(
                    429, request=httpx.Request("POST", "https://embed.test/v1/embeddings")
                ),
                body=None,
            ),
        ],
    )
    async def test_sad_embed_exhausts_4_retries_and_reraises(
        self, patched_embedder_model: MagicMock, transient_exc: Exception
    ) -> None:
        patched_embedder_model.embeddings.create.side_effect = transient_exc
        embedder = DocumentEmbedder(dimensions=2)

        with pytest.raises(type(transient_exc)):
            await embedder._embed(["always fails"])

        assert patched_embedder_model.embeddings.create.await_count == 4

    async def test_sad_embed_does_not_retry_non_retryable_errors(
        self, patched_embedder_model: MagicMock
    ) -> None:
        auth_err = AuthenticationError(
            message="Invalid API key",
            response=httpx.Response(
                401, request=httpx.Request("POST", "https://embed.test/v1/embeddings")
            ),
            body=None,
        )
        patched_embedder_model.embeddings.create.side_effect = auth_err
        embedder = DocumentEmbedder(dimensions=2)

        with pytest.raises(AuthenticationError):
            await embedder._embed(["unauthorized"])

        assert patched_embedder_model.embeddings.create.await_count == 1


# ---------------------------------------------------------------------------
# __call__: Filtering, Batching, Concurrency, and Sad Paths
# ---------------------------------------------------------------------------


@pytest.mark.anyio
class TestDocumentEmbedderCall:
    async def test_happy_prefers_embed_text_and_falls_back_to_content(
        self, patched_embedder_model: MagicMock
    ) -> None:
        c1 = make_chunk(content="raw 1", embed_text="  enriched 1  ")
        c2 = make_chunk(content="raw 2 only", embed_text=None)
        c3 = make_chunk(content="raw 3 fallback", embed_text="")
        patched_embedder_model.embeddings.create.return_value = make_embed_response(
            [[1.0], [2.0], [3.0]]
        )
        embedder = DocumentEmbedder(dimensions=1)

        result = await embedder([c1, c2, c3])

        assert len(result) == 3
        assert all(isinstance(item, EmbeddedChunk) for item in result)
        assert [item.chunk.id for item in result] == [c1.id, c2.id, c3.id]
        assert [item.vectors for item in result] == [[1.0], [2.0], [3.0]]
        patched_embedder_model.embeddings.create.assert_awaited_once_with(
            input=["enriched 1", "raw 2 only", "raw 3 fallback"],
            encoding_format="float",
            dimensions=1,
            model=embedder.model_name,
        )

    async def test_edge_filters_empty_and_whitespace_chunks(
        self, patched_embedder_model: MagicMock
    ) -> None:
        empty_1 = make_chunk(content=None, embed_text=None, chunk_type="image")
        empty_2 = make_chunk(content="   \n\t ", embed_text="")
        valid = make_chunk(content="keep me", embed_text=None)
        patched_embedder_model.embeddings.create.return_value = make_embed_response([[0.5, 0.5]])

        result = await DocumentEmbedder(dimensions=2)([empty_1, valid, empty_2])

        assert len(result) == 1
        assert result[0].chunk.id == valid.id
        assert result[0].vectors == [0.5, 0.5]
        patched_embedder_model.embeddings.create.assert_awaited_once()
        assert patched_embedder_model.embeddings.create.call_args.kwargs["input"] == ["keep me"]

    async def test_edge_returns_empty_without_api_call_when_no_valid_chunks(
        self, patched_embedder_model: MagicMock
    ) -> None:
        embedder = DocumentEmbedder()

        assert await embedder([]) == []
        assert (
            await embedder(
                [
                    make_chunk(content=None, embed_text=None),
                    make_chunk(content="   ", embed_text="\n\t"),
                ]
            )
            == []
        )
        patched_embedder_model.embeddings.create.assert_not_awaited()

    async def test_happy_splits_into_batches_and_preserves_order(
        self, patched_embedder_model: MagicMock
    ) -> None:
        chunks = [make_chunk(embed_text=f"chunk-{i}") for i in range(5)]

        async def _fake_create(*, input: list[str], **kwargs) -> MagicMock:
            return make_embed_response([[float(idx)] for idx, _ in enumerate(input)])

        patched_embedder_model.embeddings.create.side_effect = _fake_create
        embedder = DocumentEmbedder(batch_size=2, dimensions=1)

        result = await embedder(chunks)

        assert [r.chunk.id for r in result] == [c.id for c in chunks]
        assert patched_embedder_model.embeddings.create.await_count == 3
        batch_inputs = [
            call.kwargs["input"]
            for call in patched_embedder_model.embeddings.create.call_args_list
        ]
        assert batch_inputs == [
            ["chunk-0", "chunk-1"],
            ["chunk-2", "chunk-3"],
            ["chunk-4"],
        ]

    async def test_edge_enforces_max_concurrency_semaphore(
        self, patched_embedder_model: MagicMock
    ) -> None:
        in_flight = 0
        peak_in_flight = 0

        async def _slow_create(*, input: list[str], **kwargs) -> MagicMock:
            nonlocal in_flight, peak_in_flight
            in_flight += 1
            peak_in_flight = max(peak_in_flight, in_flight)
            await asyncio.sleep(0.01)
            in_flight -= 1
            return make_embed_response([[1.0] for _ in input])

        patched_embedder_model.embeddings.create.side_effect = _slow_create
        chunks = [make_chunk(embed_text=f"item-{i}") for i in range(6)]
        embedder = DocumentEmbedder(max_concurrency=2, batch_size=1, dimensions=1)

        result = await embedder(chunks)

        assert len(result) == 6
        assert peak_in_flight <= 2

    async def test_edge_returns_empty_when_internal_embed_returns_none(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        embedder = DocumentEmbedder()
        monkeypatch.setattr(embedder, "_embed", AsyncMock(return_value=None))

        result = await embedder([make_chunk(embed_text="text")])

        assert result == []

    async def test_sad_batch_exception_propagates(
        self, patched_embedder_model: MagicMock
    ) -> None:
        patched_embedder_model.embeddings.create.side_effect = RuntimeError(
            "Unexpected provider error"
        )
        embedder = DocumentEmbedder()

        with pytest.raises(RuntimeError, match="Unexpected provider error"):
            await embedder([make_chunk(embed_text="boom")])


# ---------------------------------------------------------------------------
# embed_query
# ---------------------------------------------------------------------------


@pytest.mark.anyio
class TestDocumentEmbedderEmbedQuery:
    async def test_happy_embed_query_returns_single_vector(
        self, patched_embedder_model: MagicMock
    ) -> None:
        patched_embedder_model.embeddings.create.return_value = make_embed_response(
            [[0.25, 0.75]]
        )
        embedder = DocumentEmbedder(model_name="test-embed", dimensions=2)

        vec = await embedder.embed_query("what is hybrid rag?")

        assert vec == [0.25, 0.75]
        patched_embedder_model.embeddings.create.assert_awaited_once_with(
            input=["what is hybrid rag?"],
            encoding_format="float",
            dimensions=2,
            model="test-embed",
        )

    @pytest.mark.parametrize("empty_return", [[], None])
    async def test_sad_embed_query_raises_when_no_vectors_returned(
        self, monkeypatch: pytest.MonkeyPatch, empty_return: list | None
    ) -> None:
        embedder = DocumentEmbedder()
        monkeypatch.setattr(embedder, "_embed", AsyncMock(return_value=empty_return))

        with pytest.raises(ValueError, match="no vector embeddings"):
            await embedder.embed_query("empty response")
