"""Offline unit tests for deferred conversation creation and first-topic auto-renaming."""

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID, uuid4

from fastapi import FastAPI
from pydantic import ValidationError
import pytest
from sqlalchemy.dialects import postgresql

from exceptions.app_exception import NotFoundException
from middlewares.cors import DEFAULT_CORS_EXPOSE_HEADERS
from modules.personal_chat.agent.model import RunStatus
from modules.personal_chat.agent.orchestrator import ChatOrchestratorService
from modules.personal_chat.agent.repository import AgentRunRepository
from modules.personal_chat.agent.router import router as agent_router
from modules.personal_chat.agent.run_manager import AgentRunManager
from modules.personal_chat.agent.schema import (
    SendChatMessageRequest,
    StartConversationMessageRequest,
)
from modules.personal_chat.chat.model import (
    ConversationStatus,
    MessageRole,
)
from modules.personal_chat.chat.repository import ChatRepository
from modules.personal_chat.chat.router import router as chat_router
from modules.personal_chat.chat.schema import EffectiveChatContext
from modules.personal_chat.chat.service import ChatService
from modules.personal_chat.chat.title_generator import (
    ConversationTitleGenerator,
    DEFAULT_CONVERSATION_TITLE,
    derive_fallback_title,
    is_default_conversation_title,
    sanitize_generated_title,
)
from modules.rag.ingestion_pipeline.model import IngestionStatus
from modules.router.personal_chat.schema import RouterStreamEvent
from shares.route_enums import PipelineRoute


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _make_fake_session_factory():
    opened = {"count": 0, "closed": 0}

    @asynccontextmanager
    async def _cm():
        opened["count"] += 1
        db = MagicMock()
        db.commit = AsyncMock()
        db.rollback = AsyncMock()
        try:
            yield db
        finally:
            opened["closed"] += 1

    return _cm, opened


# =====================================================================
# 1. OpenAPI Contracts, Request Validation & CORS Headers
# =====================================================================


def test_start_message_route_openapi_and_validation() -> None:
    app = FastAPI()
    app.include_router(chat_router)
    app.include_router(agent_router)
    schema = app.openapi()

    assert "/api/private/chat/messages" in schema["paths"]
    assert "X-Conversation-Id" in DEFAULT_CORS_EXPOSE_HEADERS

    list_params = {
        p["name"]: p
        for p in schema["paths"]["/api/private/chat/conversations"]["get"]["parameters"]
    }
    assert "include_empty" in list_params
    assert list_params["include_empty"]["schema"]["default"] is False

    # Cannot start a conversation with blank content and no attachments
    with pytest.raises(ValidationError):
        StartConversationMessageRequest(content="   ")

    # CamelCase validation works
    folder_id = uuid4()
    req = StartConversationMessageRequest.model_validate(
        {
            "content": "  Explain PostgreSQL MVCC  ",
            "folderId": str(folder_id),
            "customInstructions": "Be concise",
            "modelOverride": "gpt-4o",
            "stream": True,
        }
    )
    assert req.content == "Explain PostgreSQL MVCC"
    assert req.folder_id == folder_id
    assert req.title is None


# =====================================================================
# 2. Empty Conversation Filtering in ChatRepository & ChatService
# =====================================================================


@pytest.mark.asyncio
async def test_list_conversations_excludes_empty_by_default() -> None:
    user_id = uuid4()
    captured_sql: list[str] = []

    class _CapturingDB:
        async def execute(self, stmt):
            compiled = str(
                stmt.compile(
                    dialect=postgresql.dialect(),
                    compile_kwargs={"literal_binds": False},
                )
            )
            captured_sql.append(compiled)
            res = MagicMock()
            res.scalars.return_value.all.return_value = []
            return res

    repo = ChatRepository(db=_CapturingDB())  # type: ignore[arg-type]

    # Default (include_empty=False) filters out empty conversations
    await repo.list_conversations(owner_user_id=user_id)
    assert "active_leaf_message_id IS NOT NULL" in captured_sql[-1]
    assert "turn_count >" in captured_sql[-1]

    # Explicit include_empty=True skips the non-empty filter
    await repo.list_conversations(owner_user_id=user_id, include_empty=True)
    assert "active_leaf_message_id IS NOT NULL" not in captured_sql[-1]

    # Service forwards include_empty flag
    mock_repo = SimpleNamespace(
        list_conversations=AsyncMock(return_value=([], False)),
    )
    service = ChatService(repo=mock_repo, memory_service=None, s3_service=None)  # type: ignore[arg-type]
    await service.list_conversations(owner_user_id=user_id)
    assert mock_repo.list_conversations.await_args.kwargs["include_empty"] is False

    await service.list_conversations(owner_user_id=user_id, include_empty=True)
    assert mock_repo.list_conversations.await_args.kwargs["include_empty"] is True


@pytest.mark.asyncio
async def test_update_conversation_title_if_default_sql_guard() -> None:
    conv_id = uuid4()
    user_id = uuid4()
    captured_sql: list[str] = []

    class _FakeDB:
        def __init__(self, returned_id):
            self._returned_id = returned_id
            self.flush = AsyncMock()

        async def execute(self, stmt):
            captured_sql.append(str(stmt.compile(dialect=postgresql.dialect())))
            res = MagicMock()
            res.scalar_one_or_none.return_value = self._returned_id
            return res

    db_hit = _FakeDB(conv_id)
    repo_hit = AgentRunRepository(db=db_hit)  # type: ignore[arg-type]
    assert (
        await repo_hit.update_conversation_title_if_default(
            conversation_id=conv_id,
            owner_user_id=user_id,
            new_title="Postgres Connection Pooling",
        )
        is True
    )
    db_hit.flush.assert_awaited_once()
    assert "lower(trim(" in captured_sql[-1].lower()

    # Conditional guard misses if user already renamed the chat
    db_miss = _FakeDB(None)
    repo_miss = AgentRunRepository(db=db_miss)  # type: ignore[arg-type]
    assert (
        await repo_miss.update_conversation_title_if_default(
            conversation_id=conv_id,
            owner_user_id=user_id,
            new_title="Should Not Overwrite",
        )
        is False
    )
    db_miss.flush.assert_not_awaited()


# =====================================================================
# 3. Title Sanitizer, Deterministic Fallback & LLM Generator
# =====================================================================


def test_title_sanitization_and_deterministic_fallback() -> None:
    assert is_default_conversation_title("New Chat") is True
    assert is_default_conversation_title("  new chat  ") is True
    assert is_default_conversation_title(None) is True
    assert is_default_conversation_title("Kubernetes Networking") is False

    assert sanitize_generated_title('Title: "Redis Lock Debugging."') == "Redis Lock Debugging"
    assert sanitize_generated_title("## **Q4 Sales Breakdown**:") == "Q4 Sales Breakdown"
    assert sanitize_generated_title("New Chat") is None
    assert sanitize_generated_title("Untitled") is None

    long_title = "This is a very long generated title that should truncate cleanly on a word boundary without cutting words"
    cleaned_long = sanitize_generated_title(long_title, max_chars=45)
    assert cleaned_long is not None
    assert len(cleaned_long) <= 45
    assert not cleaned_long.endswith(" ")

    # Fallback strips polite greetings/filler and keeps actual topic
    fb = derive_fallback_title(
        user_query="Hi Rem, can you please help me debug PostgreSQL deadlocks?"
    )
    assert fb == "Debug PostgreSQL deadlocks?"

    # Attachment-only fallback
    assert derive_fallback_title(
        user_query="",
        attachment_filenames=["Q4_Financials.pdf"],
    ) == "Q4_Financials.pdf"
    assert derive_fallback_title(
        user_query="",
        attachment_filenames=["Q4_Financials.pdf", "chart.png", "notes.md"],
    ) == "Q4_Financials.pdf & 2 more"


@pytest.mark.asyncio
async def test_conversation_title_generator_llm_and_error_fallback() -> None:
    fake_client = MagicMock()
    gen = ConversationTitleGenerator(client=fake_client, model_name="fast-model")

    with patch(
        "modules.personal_chat.chat.title_generator.parse_structured_completion",
        new=AsyncMock(
            return_value=(
                SimpleNamespace(title='"PostgreSQL MVCC Explained."'),
                "",
            )
        ),
    ):
        title = await gen.generate_title(
            user_query="How does PostgreSQL MVCC handle concurrent reads and writes?"
        )
        assert title == "PostgreSQL MVCC Explained"

    # Network/provider failure falls back cleanly instead of raising
    with patch(
        "modules.personal_chat.chat.title_generator.parse_structured_completion",
        new=AsyncMock(side_effect=RuntimeError("LLM offline")),
    ):
        fallback = await gen.generate_title(
            user_query="Hello, please explain Kubernetes Ingress controllers"
        )
        assert fallback == "Explain Kubernetes Ingress controllers"


# =====================================================================
# 4. Atomic Conversation Creation on First Message & Auto-Rename SSE
# =====================================================================


@pytest.mark.asyncio
async def test_start_new_conversation_rejects_invalid_folder_without_creating_chat() -> None:
    user_id = uuid4()
    missing_folder_id = uuid4()
    session_factory, _ = _make_fake_session_factory()
    create_conv_mock = AsyncMock()

    class _FakeChatRepo:
        def __init__(self, db):
            self.db = db

        async def get_owned_folder(self, *, owner_user_id, folder_id):
            return None

        async def create_conversation(self, **kwargs):
            return await create_conv_mock(**kwargs)

    with patch("modules.personal_chat.agent.orchestrator.ChatRepository", _FakeChatRepo):
        orch = ChatOrchestratorService(
            query_router=SimpleNamespace(),
            memory_service=MagicMock(),
            run_manager=AgentRunManager(),
            session_factory_provider=lambda: session_factory,
            mcp_tools_resolver=AsyncMock(return_value=None),
        )
        with pytest.raises(NotFoundException) as exc_info:
            await orch.start_new_conversation_turn(
                owner_user_id=user_id,
                payload=StartConversationMessageRequest(
                    content="Start in invalid folder",
                    folder_id=missing_folder_id,
                ),
            )

    assert exc_info.value.error_code == "FOLDER_NOT_FOUND"
    create_conv_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_start_new_conversation_creates_atomically_pins_docs_and_auto_renames() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    folder_id = uuid4()
    pdf_doc_id = uuid4()
    img_doc_id = uuid4()
    user_msg_id = uuid4()
    assistant_msg_id = uuid4()
    run_id = uuid4()

    session_factory, counts = _make_fake_session_factory()
    run_manager = AgentRunManager()
    memory_svc = MagicMock()
    memory_svc.record_turn = AsyncMock()

    created_convs: list[dict] = []
    pinned_docs: list[UUID] = []
    title_updates: list[tuple[UUID, str]] = []

    async def _fake_stream(_req):
        yield RouterStreamEvent(
            event="token",
            route=PipelineRoute.SINGLE_STEP,
            data={"delta": "Revenue grew 18% in Q4."},
        )
        yield RouterStreamEvent(
            event="done",
            route=PipelineRoute.SINGLE_STEP,
            data={
                "model_answer": "Revenue grew 18% in Q4.",
                "model_name": "gpt-4o-mini",
            },
        )

    class _FakeChatRepo:
        def __init__(self, db):
            self.db = db

        async def get_owned_folder(self, *, owner_user_id, folder_id):
            return SimpleNamespace(id=folder_id)

        async def get_owned_documents_by_ids(self, *, owner_user_id, document_ids):
            docs = {
                pdf_doc_id: SimpleNamespace(
                    id=pdf_doc_id,
                    filename="q4_report.pdf",
                    file_type="pdf",
                    mime_type="application/pdf",
                    storage_key="s3/q4_report.pdf",
                    status=IngestionStatus.COMPLETED,
                    file_size_bytes=1024,
                ),
                img_doc_id: SimpleNamespace(
                    id=img_doc_id,
                    filename="chart.png",
                    file_type="png",
                    mime_type="image/png",
                    storage_key="s3/chart.png",
                    status=IngestionStatus.COMPLETED,
                    file_size_bytes=512,
                ),
            }
            return [docs[d] for d in document_ids if d in docs]

        async def create_conversation(self, **kwargs):
            created_convs.append(kwargs)
            return SimpleNamespace(id=conv_id, **kwargs)

        async def pin_document_to_conversation(self, *, conversation_id, document_id, pinned_by_user_id):
            assert conversation_id == conv_id
            pinned_docs.append(document_id)

    class _FakeChatSvc:
        def __init__(self, repo, memory_service, s3_service):
            pass

        async def resolve_effective_context(self, *, owner_user_id, conversation_id):
            return EffectiveChatContext(
                conversation_id=conversation_id,
                folder_id=folder_id,
                pinned_document_ids=[pdf_doc_id],
                effective_model="gpt-4o-mini",
            )

    class _FakeAgentRepo:
        def __init__(self, db):
            self.db = db

        async def create_message(self, **kwargs):
            mid = user_msg_id if kwargs["role"] == MessageRole.USER else assistant_msg_id
            return SimpleNamespace(id=mid, created_at=_now(), **kwargs)

        async def create_run(self, **kwargs):
            return SimpleNamespace(id=run_id, **kwargs)

        async def update_message(self, **kwargs):
            pass

        async def update_run(self, **kwargs):
            pass

        async def update_conversation_after_turn(self, **kwargs):
            pass

        async def update_conversation_title_if_default(self, *, conversation_id, owner_user_id, new_title):
            title_updates.append((conversation_id, new_title))
            return True

        async def release_document_locks_for_run(self, **kwargs):
            pass

        async def get_run_by_id(self, *, owner_user_id, run_id):
            return SimpleNamespace(
                id=run_id,
                conversation_id=conv_id,
                owner_user_id=user_id,
                trigger_message_id=user_msg_id,
                response_message_id=assistant_msg_id,
                route=PipelineRoute.SINGLE_STEP,
                status=RunStatus.COMPLETED,
                router_reason=None,
                plan_json=None,
                model_name="gpt-4o-mini",
                prompt_tokens=10,
                completion_tokens=6,
                estimated_cost_usd=Decimal("0.000005"),
                latency_ms=20,
                error_message=None,
                started_at=_now(),
                completed_at=_now(),
                created_at=_now(),
            )

        async def get_message_by_id(self, **kwargs):
            return SimpleNamespace(id=assistant_msg_id, created_at=_now())

    fake_title_gen = SimpleNamespace(
        generate_title=AsyncMock(return_value="Q4 Revenue Growth Summary")
    )

    with (
        patch("modules.personal_chat.agent.orchestrator.ChatRepository", _FakeChatRepo),
        patch("modules.personal_chat.agent.orchestrator.ChatService", _FakeChatSvc),
        patch("modules.personal_chat.agent.orchestrator.AgentRunRepository", _FakeAgentRepo),
    ):
        orch = ChatOrchestratorService(
            query_router=SimpleNamespace(stream=_fake_stream),
            memory_service=memory_svc,
            run_manager=run_manager,
            session_factory_provider=lambda: session_factory,
            mcp_tools_resolver=AsyncMock(return_value=None),
            attachment_loader=SimpleNamespace(load=AsyncMock(return_value=([], []))),
            title_generator=fake_title_gen,  # type: ignore[arg-type]
        )

        handle, returned_conv_id, returned_run_id, _, _ = (
            await orch.start_new_conversation_turn(
                owner_user_id=user_id,
                payload=StartConversationMessageRequest(
                    content="Summarize Q4 revenue growth from the attached report",
                    folder_id=folder_id,
                    attachment_document_ids=[pdf_doc_id, img_doc_id],
                    stream=True,
                ),
            )
        )
        assert returned_conv_id == conv_id
        assert returned_run_id == run_id

        result = await run_manager.await_completion(
            run_id=run_id,
            owner_user_id=user_id,
        )
        assert result is not None
        assert result.conversation_id == conv_id
        assert result.conversation_title == "Q4 Revenue Growth Summary"

        # Conversation created once with default placeholder, non-image PDF pinned (image skipped)
        assert len(created_convs) == 1
        assert created_convs[0]["title"] == DEFAULT_CONVERSATION_TITLE
        assert created_convs[0]["folder_id"] == folder_id
        assert pinned_docs == [pdf_doc_id]

        # Auto-title persisted conditionally and broadcast via SSE
        assert title_updates == [(conv_id, "Q4 Revenue Growth Summary")]
        events = [ev async for ev in handle.subscribe(after_seq=0)]
        title_events = [ev for ev in events if ev.event == "conversation_title_updated"]
        assert len(title_events) == 1
        assert title_events[0].data == {
            "conversation_id": str(conv_id),
            "title": "Q4 Revenue Growth Summary",
        }
        assert counts["count"] == counts["closed"]


@pytest.mark.asyncio
async def test_auto_title_respects_custom_title_and_turn_index_and_attachment_only_first_turn() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    user_msg_id = uuid4()
    assistant_msg_id = uuid4()
    run_id = uuid4()
    img_doc_id = uuid4()

    session_factory, _ = _make_fake_session_factory()
    memory_svc = MagicMock()
    memory_svc.record_turn = AsyncMock()

    async def _fake_stream(_req):
        yield RouterStreamEvent(
            event="done",
            route=PipelineRoute.SINGLE_STEP,
            data={
                "model_answer": "This screenshot shows a Kubernetes CrashLoopBackOff error in auth-service.",
                "model_name": "gpt-4o-mini",
            },
        )

    def _build_orchestrator(*, conv_title: str, next_turn: int, title_update_succeeds: bool, title_gen):
        class _FakeChatRepo:
            def __init__(self, db):
                self.db = db

            async def get_conversation_by_id(self, **kwargs):
                return SimpleNamespace(
                    id=conv_id,
                    owner_user_id=user_id,
                    title=conv_title,
                    status=ConversationStatus.ACTIVE,
                    active_leaf_message_id=None,
                )

            async def get_owned_documents_by_ids(self, *, owner_user_id, document_ids):
                return [
                    SimpleNamespace(
                        id=img_doc_id,
                        filename="k8s_error.png",
                        file_type="png",
                        mime_type="image/png",
                        storage_key="s3/k8s_error.png",
                        status=IngestionStatus.COMPLETED,
                        file_size_bytes=512,
                    )
                ]

        class _FakeChatSvc:
            def __init__(self, repo, memory_service, s3_service):
                pass

            async def resolve_effective_context(self, **kwargs):
                return EffectiveChatContext(
                    conversation_id=conv_id,
                    effective_model="gpt-4o-mini",
                )

        class _FakeAgentRepo:
            def __init__(self, db):
                self.db = db

            async def has_pending_hil(self, **kwargs):
                return False

            async def get_next_turn_index(self, **kwargs):
                return next_turn

            async def create_message(self, **kwargs):
                mid = user_msg_id if kwargs["role"] == MessageRole.USER else assistant_msg_id
                return SimpleNamespace(id=mid, created_at=_now(), **kwargs)

            async def create_run(self, **kwargs):
                return SimpleNamespace(id=run_id, **kwargs)

            async def update_message(self, **kwargs):
                pass

            async def update_run(self, **kwargs):
                pass

            async def update_conversation_after_turn(self, **kwargs):
                pass

            async def update_conversation_title_if_default(self, **kwargs):
                return title_update_succeeds

            async def release_document_locks_for_run(self, **kwargs):
                pass

            async def get_run_by_id(self, **kwargs):
                return None

            async def get_message_by_id(self, **kwargs):
                return SimpleNamespace(id=assistant_msg_id, created_at=_now())

        return _FakeChatRepo, _FakeChatSvc, _FakeAgentRepo

    # Case 1: Custom title on Turn 1 -> never calls title generator
    gen_custom = SimpleNamespace(generate_title=AsyncMock(return_value="Ignored"))
    r1_repo, r1_svc, r1_agent = _build_orchestrator(
        conv_title="My Custom Thread",
        next_turn=1,
        title_update_succeeds=True,
        title_gen=gen_custom,
    )
    with (
        patch("modules.personal_chat.agent.orchestrator.ChatRepository", r1_repo),
        patch("modules.personal_chat.agent.orchestrator.ChatService", r1_svc),
        patch("modules.personal_chat.agent.orchestrator.AgentRunRepository", r1_agent),
    ):
        rm = AgentRunManager()
        orch = ChatOrchestratorService(
            query_router=SimpleNamespace(stream=_fake_stream),
            memory_service=memory_svc,
            run_manager=rm,
            session_factory_provider=lambda: session_factory,
            mcp_tools_resolver=AsyncMock(return_value=None),
            title_generator=gen_custom,  # type: ignore[arg-type]
        )
        await orch.start_message_turn(
            owner_user_id=user_id,
            conversation_id=conv_id,
            payload=SendChatMessageRequest(content="Hello world question"),
        )
        await rm.await_completion(run_id=run_id, owner_user_id=user_id)
        gen_custom.generate_title.assert_not_awaited()

    # Case 2: Turn 2 even on default title -> never auto-renames past first topic
    gen_turn2 = SimpleNamespace(generate_title=AsyncMock(return_value="Ignored"))
    r2_repo, r2_svc, r2_agent = _build_orchestrator(
        conv_title="New Chat",
        next_turn=2,
        title_update_succeeds=True,
        title_gen=gen_turn2,
    )
    with (
        patch("modules.personal_chat.agent.orchestrator.ChatRepository", r2_repo),
        patch("modules.personal_chat.agent.orchestrator.ChatService", r2_svc),
        patch("modules.personal_chat.agent.orchestrator.AgentRunRepository", r2_agent),
    ):
        rm = AgentRunManager()
        orch = ChatOrchestratorService(
            query_router=SimpleNamespace(stream=_fake_stream),
            memory_service=memory_svc,
            run_manager=rm,
            session_factory_provider=lambda: session_factory,
            mcp_tools_resolver=AsyncMock(return_value=None),
            title_generator=gen_turn2,  # type: ignore[arg-type]
        )
        await orch.start_message_turn(
            owner_user_id=user_id,
            conversation_id=conv_id,
            payload=SendChatMessageRequest(content="Second turn message"),
        )
        await rm.await_completion(run_id=run_id, owner_user_id=user_id)
        gen_turn2.generate_title.assert_not_awaited()

    # Case 3: Attachment-only Turn 1 -> uses assistant_answer + filename to generate topic title
    gen_att = SimpleNamespace(
        generate_title=AsyncMock(return_value="Auth Service CrashLoopBackOff")
    )
    r3_repo, r3_svc, r3_agent = _build_orchestrator(
        conv_title="New Chat",
        next_turn=1,
        title_update_succeeds=True,
        title_gen=gen_att,
    )
    with (
        patch("modules.personal_chat.agent.orchestrator.ChatRepository", r3_repo),
        patch("modules.personal_chat.agent.orchestrator.ChatService", r3_svc),
        patch("modules.personal_chat.agent.orchestrator.AgentRunRepository", r3_agent),
    ):
        rm = AgentRunManager()
        orch = ChatOrchestratorService(
            query_router=SimpleNamespace(stream=_fake_stream),
            memory_service=memory_svc,
            run_manager=rm,
            session_factory_provider=lambda: session_factory,
            mcp_tools_resolver=AsyncMock(return_value=None),
            attachment_loader=SimpleNamespace(load=AsyncMock(return_value=([], []))),
            title_generator=gen_att,  # type: ignore[arg-type]
        )
        handle, _, _, _ = await orch.start_message_turn(
            owner_user_id=user_id,
            conversation_id=conv_id,
            payload=SendChatMessageRequest(
                content="",
                attachment_document_ids=[img_doc_id],
            ),
        )
        res = await rm.await_completion(run_id=run_id, owner_user_id=user_id)
        assert res is not None
        assert res.conversation_title == "Auth Service CrashLoopBackOff"
        gen_att.generate_title.assert_awaited_once()
        call_kwargs = gen_att.generate_title.await_args.kwargs
        assert call_kwargs["attachment_filenames"] == ["k8s_error.png"]
        assert "CrashLoopBackOff" in (call_kwargs["assistant_answer"] or "")
        events = [ev async for ev in handle.subscribe(after_seq=0)]
        assert any(
            ev.event == "conversation_title_updated"
            and ev.data["title"] == "Auth Service CrashLoopBackOff"
            for ev in events
        )
