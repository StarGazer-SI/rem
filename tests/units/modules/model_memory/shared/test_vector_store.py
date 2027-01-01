from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from qdrant_client.models import (
    Distance,
    HasIdCondition,
    Modifier,
    PayloadSchemaType,
    RrfQuery,
    SparseVector,
)

from core.settings import settings
from modules.model_memory.shared.schema import (
    MemoryTurnSummary,
    TopicBrief,
)
from modules.model_memory.shared.vector_store import TopicMemoryVectorStore as PersonalMemoryVectorStore


class _FakeEmbedder:
    def __init__(self, dim: int = 4) -> None:
        self.dimensions = dim
        self.detected_dimensions = dim
        self.embed_calls: list[list[str]] = []
        self.query_calls: list[str] = []

    async def _embed(self, texts: list[str]) -> list[list[float]]:
        self.embed_calls.append(list(texts))
        return [[0.25] * self.dimensions for _ in texts]

    async def embed_query(self, query: str) -> list[float]:
        self.query_calls.append(query)
        return [0.5] * self.dimensions


def _make_mock_qdrant_client(*, exists: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        collection_exists=AsyncMock(return_value=exists),
        create_collection=AsyncMock(),
        create_payload_index=AsyncMock(),
        upsert=AsyncMock(),
        query_points=AsyncMock(return_value=SimpleNamespace(points=[])),
        set_payload=AsyncMock(),
        delete=AsyncMock(),
    )


def test_user_memory_collection_name_isolation_and_validation() -> None:
    user_a = uuid4()
    user_b = uuid4()

    coll_a = settings.user_memory_collection_name(user_a)
    coll_b = settings.user_memory_collection_name(user_b)
    rag_coll_a = settings.user_collection_name(user_a)

    assert coll_a != coll_b
    assert coll_a != rag_coll_a
    assert coll_a.endswith(f"_memory_{user_a}")
    assert settings.user_memory_collection_name(str(user_a)) == coll_a

    with pytest.raises(ValueError):
        settings.user_memory_collection_name("not-a-uuid")
    with pytest.raises(ValueError):
        settings.user_memory_collection_name("   ")


@pytest.mark.asyncio
async def test_ensure_collection_creates_topic_only_dense_sparse_and_indexes() -> None:
    user_id = uuid4()
    mock_client = _make_mock_qdrant_client(exists=False)
    embedder = _FakeEmbedder(dim=8)
    store = PersonalMemoryVectorStore(
        embedder=embedder,
        client=mock_client,
        sparse_enabled=True,
        sparse_doc_fn=lambda texts: ([[1, 2] for _ in texts], [[0.6, 0.4] for _ in texts]),
        sparse_query_fn=lambda texts: ([[1] for _ in texts], [[1.0] for _ in texts]),
    )

    coll_name = await store.ensure_collection(user_id)
    assert coll_name == settings.user_memory_collection_name(user_id)

    mock_client.create_collection.assert_awaited_once()
    create_kwargs = mock_client.create_collection.call_args.kwargs
    assert create_kwargs["collection_name"] == coll_name
    assert create_kwargs["vectors_config"]["dense"].size == 8
    assert create_kwargs["vectors_config"]["dense"].distance == Distance.COSINE
    assert create_kwargs["sparse_vectors_config"]["bm25"].modifier == Modifier.IDF

    indexed = {
        call.kwargs["field_name"]: call.kwargs["field_schema"]
        for call in mock_client.create_payload_index.call_args_list
    }
    assert indexed == {
        "conversation_id": PayloadSchemaType.UUID,
        "record_type": PayloadSchemaType.KEYWORD,
        "topic_id": PayloadSchemaType.UUID,
    }

    # Second call hits in-process cache without redundant RPCs
    await store.ensure_collection(user_id)
    assert mock_client.collection_exists.await_count == 1


@pytest.mark.asyncio
async def test_upsert_topic_embeds_title_brief_and_uncompacted_turns() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    topic_id = uuid4()

    mock_client = _make_mock_qdrant_client(exists=True)
    embedder = _FakeEmbedder(dim=4)
    store = PersonalMemoryVectorStore(
        embedder=embedder,
        client=mock_client,
        sparse_enabled=True,
        sparse_doc_fn=lambda texts: ([[7, 9] for _ in texts], [[0.8, 0.2] for _ in texts]),
        sparse_query_fn=lambda texts: ([[7] for _ in texts], [[1.0] for _ in texts]),
    )

    topic = TopicBrief(
        id=topic_id,
        conversation_id=conv_id,
        title="Redis Lock TTL",
        summary_brief="Turn #1: Set lock TTL to 90s.",
        turn_count=2,
        last_turn_index=2,
        is_active=True,
        is_current_focus=True,
        version=3,
        last_touched_at=datetime.now(timezone.utc),
        uncompacted_turns=[
            MemoryTurnSummary(
                turn_id=str(uuid4()),
                turn_index=2,
                user_query="Add Lua atomic unlock script?",
                assistant_answer="Yes, release only if lock token matches.",
            )
        ],
    )
    returned_topic_id = await store.upsert_topic(user_id, topic)
    assert returned_topic_id == topic_id

    # Verify embedded text includes both summary_brief and recent uncompacted turn
    embedded_text = embedder.embed_calls[0][0]
    assert "Redis Lock TTL" in embedded_text
    assert "Set lock TTL to 90s" in embedded_text
    assert "Lua atomic unlock" in embedded_text

    topic_points = mock_client.upsert.call_args.kwargs["points"]
    assert len(topic_points) == 1
    assert topic_points[0].id == str(topic_id)
    assert "dense" in topic_points[0].vector
    assert isinstance(topic_points[0].vector["bm25"], SparseVector)
    assert topic_points[0].payload["record_type"] == "topic"
    assert topic_points[0].payload["conversation_id"] == str(conv_id)
    assert "structured_facts" not in topic_points[0].payload


@pytest.mark.asyncio
async def test_search_topic_candidates_uses_pure_dense_and_reuses_precomputed_vector() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    t1 = uuid4()
    t2 = uuid4()

    mock_client = _make_mock_qdrant_client(exists=True)
    mock_client.query_points.return_value = SimpleNamespace(
        points=[
            SimpleNamespace(id=str(t1), score=1.0002),
            SimpleNamespace(id=str(t2), score=-0.05),
        ]
    )
    embedder = _FakeEmbedder(dim=4)
    sparse_query_mock = lambda texts: (_ for _ in ()).throw(AssertionError("BM25 must not run"))

    store = PersonalMemoryVectorStore(
        embedder=embedder,
        client=mock_client,
        sparse_enabled=True,
        sparse_query_fn=sparse_query_mock,
    )

    candidates = await store.search_topic_candidates(
        user_id,
        conv_id,
        "How should we configure Redis locks?",
        limit=4,
    )

    assert candidates == [(t1, 1.0), (t2, 0.0)]
    assert embedder.query_calls == ["How should we configure Redis locks?"]
    call_kwargs = mock_client.query_points.call_args.kwargs
    assert call_kwargs["using"] == "dense"
    assert "prefetch" not in call_kwargs
    must_keys = {cond.key: cond.match.value for cond in call_kwargs["query_filter"].must}
    assert must_keys == {
        "conversation_id": str(conv_id),
        "record_type": "topic",
    }


@pytest.mark.asyncio
async def test_search_topics_for_read_hybrid_rrf_and_stopword_fallback() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    topic_id = uuid4()

    mock_client = _make_mock_qdrant_client(exists=True)
    topic_point = SimpleNamespace(
        id=str(topic_id),
        score=0.031,
        payload={
            "topic_id": str(topic_id),
            "conversation_id": str(conv_id),
            "title": "PostgreSQL Migration",
            "summary_brief": "Turn #2: Approved Alembic schema.",
            "turn_count": 3,
            "last_turn_index": 5,
            "is_active": True,
            "is_current_focus": False,
            "version": 2,
        },
    )
    mock_client.query_points.return_value = SimpleNamespace(points=[topic_point])

    store = PersonalMemoryVectorStore(
        embedder=_FakeEmbedder(dim=4),
        client=mock_client,
        sparse_enabled=True,
        sparse_doc_fn=lambda texts: ([[1] for _ in texts], [[1.0] for _ in texts]),
        sparse_query_fn=lambda texts: ([[11, 22]], [[0.7, 0.3]]),
    )

    topics = await store.search_topics_for_read(
        user_id,
        conv_id,
        "Alembic migration b2d4e6f80912",
        topic_limit=4,
    )

    assert len(topics) == 1
    assert topics[0].id == topic_id
    assert topics[0].title == "PostgreSQL Migration"
    assert topics[0].score == pytest.approx(0.031)

    call_kwargs = mock_client.query_points.call_args.kwargs
    assert isinstance(call_kwargs["query"], RrfQuery)
    assert call_kwargs["query"].rrf.k == 60
    assert call_kwargs["query"].rrf.weights == [1.3, 0.7]

    # Stopword-only BM25 falls back cleanly to pure dense
    mock_client.query_points.reset_mock()
    mock_client.query_points.return_value = SimpleNamespace(points=[])
    store_sw = PersonalMemoryVectorStore(
        embedder=_FakeEmbedder(dim=4),
        client=mock_client,
        sparse_enabled=True,
        sparse_query_fn=lambda texts: ([[]], [[]]),
    )
    topics_sw = await store_sw.search_topics_for_read(user_id, conv_id, "what about that")
    assert topics_sw == []
    assert mock_client.query_points.call_args.kwargs["using"] == "dense"
    assert "prefetch" not in mock_client.query_points.call_args.kwargs


@pytest.mark.asyncio
async def test_update_topic_flags_and_delete_conversation_points() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    t1 = uuid4()

    mock_client = _make_mock_qdrant_client(exists=True)
    store = PersonalMemoryVectorStore(
        embedder=_FakeEmbedder(dim=4),
        client=mock_client,
        sparse_enabled=False,
    )

    await store.update_topic_flags(
        user_id,
        conv_id,
        t1,
        is_active=False,
        is_current_focus=False,
        version=2,
    )
    mock_client.set_payload.assert_awaited_once()
    kwargs = mock_client.set_payload.call_args.kwargs
    assert kwargs["payload"] == {
        "is_active": False,
        "is_current_focus": False,
        "version": 2,
    }
    assert any(
        isinstance(c, HasIdCondition) and c.has_id == [str(t1)]
        for c in kwargs["points"].must
    )

    await store.delete_conversation_points(user_id, conv_id)
    mock_client.delete.assert_awaited_once()
    del_kwargs = mock_client.delete.call_args.kwargs
    assert del_kwargs["collection_name"] == settings.user_memory_collection_name(user_id)
