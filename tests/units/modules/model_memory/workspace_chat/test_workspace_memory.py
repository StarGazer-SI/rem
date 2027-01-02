from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from pydantic import ValidationError

from core.settings import settings
from modules.model_memory.shared.schema import (
    MemoryScopeType,
    MemoryWriteRequest,
    MemoryWriteResult,
    TopicAction,
)
from modules.model_memory.workspace_chat.memory_control import (
    build_workspace_zone1_memory_prefix,
)
from modules.model_memory.workspace_chat.model import (
    WorkspaceConversationTopic,
    WorkspaceMemory,
    WorkspaceMemorySyncOutbox,
    WorkspaceMemoryTurn,
)
from modules.model_memory.workspace_chat.service import WorkspaceMemoryService
from modules.model_memory.workspace_chat.vector_store import WorkspaceMemoryVectorStore


def test_workspace_memory_tables_are_physically_isolated_from_personal_chat_tables() -> None:
    for model_cls in (
        WorkspaceConversationTopic,
        WorkspaceMemoryTurn,
        WorkspaceMemorySyncOutbox,
        WorkspaceMemory,
    ):
        assert model_cls.__table__.schema == "memory"
        fk_targets = {fk.target_fullname for fk in model_cls.__table__.foreign_keys}
        assert all(not target.startswith("chat.") for target in fk_targets), (
            f"{model_cls.__name__} must not reference personal chat.* tables: {fk_targets}"
        )


def test_workspace_vector_store_uses_isolated_workspace_collection_name() -> None:
    ws_id = uuid4()
    store = WorkspaceMemoryVectorStore(embedder=MagicMock(), client=MagicMock())
    assert store.resolve_collection_name(ws_id) == settings.workspace_memory_collection_name(ws_id)
    assert f"_ws_memory_{ws_id}" in store.resolve_collection_name(ws_id)
    assert store.tenant_payload_key == "workspace_id"


def test_atomic_workspace_write_request_validation() -> None:
    ws_id = uuid4()
    stream_id = uuid4()
    msg_id = uuid4()

    # Atomic human-only message (no assistant reply!) is valid
    human_req = MemoryWriteRequest(
        workspace_id=ws_id,
        scope_type=MemoryScopeType.WORKSPACE,
        conversation_id=stream_id,
        turn_index=1,
        speaker_type="human",
        sender_name="Alice",
        message_id=msg_id,
        user_query="Let's lock Q4 pricing by Friday.",
    )
    assert human_req.resolved_tenant_id == ws_id
    assert human_req.resolved_scope.cache_prefix == "ws_memory"
    assert human_req.anchor_message_id == msg_id

    # Atomic assistant message (no user_query) is valid
    asst_req = MemoryWriteRequest(
        workspace_id=ws_id,
        scope_type=MemoryScopeType.WORKSPACE,
        conversation_id=stream_id,
        turn_index=2,
        speaker_type="assistant",
        message_id=uuid4(),
        assistant_answer="I summarized the Q4 pricing options above.",
    )
    assert asst_req.resolved_tenant_id == ws_id

    # Personal paired request still enforces non-blank user_query + assistant_answer + assistant_message_id
    with pytest.raises(ValidationError):
        MemoryWriteRequest(
            user_id=uuid4(),
            conversation_id=stream_id,
            turn_index=1,
            assistant_message_id=uuid4(),
            user_query="   ",
            assistant_answer="ok",
        )


@pytest.mark.asyncio
async def test_workspace_memory_service_serializes_concurrent_stream_writes() -> None:
    ws_id = uuid4()
    stream_id = uuid4()
    execution_order: list[int] = []
    in_flight = 0
    max_concurrent = 0

    async def _fake_ainvoke(state, config=None):
        nonlocal in_flight, max_concurrent
        in_flight += 1
        max_concurrent = max(max_concurrent, in_flight)
        idx = state["request"].turn_index
        await asyncio.sleep(0.02)
        execution_order.append(idx)
        in_flight -= 1
        return {
            "result": MemoryWriteResult(
                skipped=False,
                turn_id=uuid4(),
                primary_topic_id=uuid4(),
                topic_action_applied=TopicAction.UPSERT_ACTIVE,
            )
        }

    fake_write_graph = SimpleNamespace(ainvoke=_fake_ainvoke)
    fake_cache = SimpleNamespace(
        acquire_memory_write_lock=AsyncMock(return_value=True),
        release_memory_write_lock=AsyncMock(return_value=True),
    )

    @asynccontextmanager
    async def _session_factory():
        yield SimpleNamespace(commit=AsyncMock(), rollback=AsyncMock())

    svc = WorkspaceMemoryService(
        session_factory=_session_factory,
        write_graph=fake_write_graph,
        cache_utils=fake_cache,
        summarizer=MagicMock(),
    )
    assert svc.serialize_writes is True
    assert svc.cache_scope_prefix == "ws_memory"

    reqs = [
        MemoryWriteRequest(
            workspace_id=ws_id,
            scope_type=MemoryScopeType.WORKSPACE,
            conversation_id=stream_id,
            turn_index=i,
            speaker_type="human",
            sender_name=f"User{i}",
            message_id=uuid4(),
            user_query=f"Message #{i}",
        )
        for i in (1, 2, 3)
    ]
    results = await asyncio.gather(*(svc.record_turn(r) for r in reqs))

    assert all(not r.skipped for r in results)
    assert max_concurrent == 1
    assert execution_order == [1, 2, 3]


@pytest.mark.asyncio
async def test_workspace_zone1_prefix_only_includes_workspace_memory_and_channel_instructions() -> None:
    ws_id = uuid4()
    mem_row = SimpleNamespace(
        id=uuid4(),
        workspace_id=ws_id,
        category="rule",
        content="Always use USD for revenue reporting.",
        token_count=10,
        is_pinned=True,
        updated_at=datetime.now(timezone.utc),
    )
    fake_result = MagicMock()
    fake_result.scalars.return_value.all.return_value = [mem_row]
    fake_db = SimpleNamespace(execute=AsyncMock(return_value=fake_result))

    prefix = await build_workspace_zone1_memory_prefix(
        fake_db,  # type: ignore[arg-type]
        workspace_id=ws_id,
        channel_instructions="Keep answers brief for standups.",
    )
    assert prefix is not None
    assert "Workspace Shared Memory & Team Rules" in prefix
    assert "Always use USD for revenue reporting." in prefix
    assert "Channel Instructions" in prefix
    assert "Keep answers brief for standups." in prefix
    assert "Standing User Preferences" not in prefix
    assert "User Identity" not in prefix
