from types import SimpleNamespace
from uuid import uuid4

import pytest
from pydantic import ValidationError

from modules.mcp_server.resources.turn_memory.schema import TurnDetail
from modules.model_memory.personal_chat.schema import (
    DEFAULT_TOPIC_PRUNE_BUDGET,
    ConversationMemoryPort,
    DelegatedTaskAction,
    HilDecisionAction,
    MemoryReadContext,
    MemoryReadRequest,
    MemoryTurnPointer,
    MemoryTurnSummary,
    MemoryWriteRequest,
    OutboxOp,
    SummarizerInput,
    SummarizerOutput,
    TopicAction,
    TopicBrief,
    TopicCandidate,
    TopicRouterOutput,
    TurnActionTrace,
    TurnToSummarize,
    TurnToolAction,
)
from modules.router.personal_chat.schema import TurnPointer
from shares.route_enums import PipelineRoute


def test_topic_router_output_requires_target_topic_for_upsert() -> None:
    with pytest.raises(ValidationError, match="target_topic_id is required"):
        TopicRouterOutput(
            topic_action=TopicAction.UPSERT_ACTIVE,
            target_topic_id=None,
            topic_title="Memory Design",
            reason="Continues active topic.",
        )


def test_topic_router_output_normalizes_create_new_and_self_bridge() -> None:
    tid = uuid4()
    created = TopicRouterOutput(
        topic_action=TopicAction.CREATE_NEW,
        target_topic_id=tid,
        topic_title="  Window Viewport  ",
        reason="Shifted to CSS viewport height.",
    )
    assert created.target_topic_id is None
    assert created.topic_title == "Window Viewport"

    self_bridge = TopicRouterOutput(
        topic_action=TopicAction.UPSERT_EXISTING,
        target_topic_id=tid,
        topic_title="Memory Design",
        secondary_topic_id=tid,
        reason="Returned to Memory Design.",
    )
    assert self_bridge.secondary_topic_id is None


def test_summarizer_output_validates_non_empty_brief() -> None:
    out = SummarizerOutput(
        topic_title="  Memory Architecture  ",
        updated_summary_brief="  ### Standing Rules\n- Turn #1: Postgres is primary.  ",
    )
    assert out.topic_title == "Memory Architecture"
    assert out.updated_summary_brief.startswith("### Standing Rules")

    with pytest.raises(ValidationError):
        SummarizerOutput(topic_title="Memory", updated_summary_brief="   ")


def test_memory_turn_summary_and_action_trace_are_compatible_with_mcp_turn_detail() -> None:
    trace = TurnActionTrace(
        route="agentic",
        tools=[
            TurnToolAction(
                tool="run_duckdb_sql",
                target="SELECT SUM(revenue) FROM q4",
                ok=True,
            )
        ],
        delegated_tasks=[
            DelegatedTaskAction(
                title="Audit Q4 revenue",
                status="succeeded",
                outcome="Total Q4 revenue is $4.2M.",
            )
        ],
        hil_decisions=[
            HilDecisionAction(
                action="send_email",
                decision="approved",
            )
        ],
        documents_touched=["Q4 Financial Summary"],
    )
    turn = MemoryTurnSummary(
        turn_id=str(uuid4()),
        turn_index=4,
        topic_id=uuid4(),
        is_compacted=False,
        token_count=42,
        user_query="Should we use Redis or Postgres?",
        assistant_answer="Postgres is source of truth; Redis is 24h cache.",
        action_trace=trace,
    )
    detail = TurnDetail.model_validate(turn.model_dump(mode="json"))
    assert detail.turn_id == turn.turn_id
    assert detail.turn_index == 4
    assert detail.user_query == turn.user_query
    assert detail.assistant_answer == turn.assistant_answer
    assert detail.action_trace is not None
    assert detail.action_trace["route"] == "agentic"


def test_memory_turn_pointer_is_compatible_with_router_turn_pointer() -> None:
    pointer = MemoryTurnPointer(
        turn_id=str(uuid4()),
        summary="Defined Topic Buckets v2.",
        turn_index=2,
        topic_id=uuid4(),
        score=0.88,
    )
    router_pointer = TurnPointer.model_validate(pointer.model_dump())
    assert router_pointer.turn_id == pointer.turn_id
    assert router_pointer.summary == pointer.summary
    assert router_pointer.turn_index == 2
    assert router_pointer.score == pytest.approx(0.88)


def test_topic_brief_validates_from_orm_like_attributes_without_structured_facts() -> None:
    orm_like = SimpleNamespace(
        id=uuid4(),
        conversation_id=uuid4(),
        title="Memory Management",
        summary_brief="### Standing Decisions\n- Turn #1: Postgres + Qdrant + Redis.",
        turn_count=3,
        last_turn_index=4,
        uncompacted_token_est=620,
        needs_recompaction=False,
        is_active=True,
        is_current_focus=True,
        version=2,
        last_touched_at=None,
    )
    brief = TopicBrief.model_validate(orm_like)
    assert brief.title == "Memory Management"
    assert brief.uncompacted_token_est == 620
    assert brief.needs_recompaction is False
    assert brief.version == 2
    assert not hasattr(brief, "structured_facts")


def test_summarizer_input_and_write_request_reject_blank_text_and_duplicate_turns() -> None:
    with pytest.raises(ValidationError):
        SummarizerInput(
            topic_title="Test",
            turns=[
                TurnToSummarize(
                    turn_index=1,
                    user_query="   ",
                    assistant_answer="Valid reply",
                )
            ],
        )

    with pytest.raises(ValidationError, match="duplicate turn_index"):
        SummarizerInput(
            topic_title="Test",
            turns=[
                TurnToSummarize(turn_index=2, user_query="Q1", assistant_answer="A1"),
                TurnToSummarize(turn_index=2, user_query="Q2", assistant_answer="A2"),
            ],
        )

    with pytest.raises(ValidationError):
        MemoryWriteRequest(
            user_id=uuid4(),
            conversation_id=uuid4(),
            turn_index=1,
            assistant_message_id=uuid4(),
            user_query="Valid query",
            assistant_answer="\n\t",
        )


def test_v2_defaults_outbox_enum_and_protocol_contract() -> None:
    assert DEFAULT_TOPIC_PRUNE_BUDGET.max_k == 2
    assert DEFAULT_TOPIC_PRUNE_BUDGET.min_score == pytest.approx(0.45)
    assert DEFAULT_TOPIC_PRUNE_BUDGET.relative_ratio == pytest.approx(0.65)
    assert DEFAULT_TOPIC_PRUNE_BUDGET.token_budget == 3500

    assert OutboxOp.UPSERT_TOPIC.value == "upsert_topic"
    assert OutboxOp.DELETE_CONVERSATION.value == "delete_conversation"

    req = MemoryReadRequest(
        user_id=uuid4(),
        conversation_id=uuid4(),
        query="  Back to memory  ",
        route=PipelineRoute.SNAPSHOT,
    )
    assert req.query == "Back to memory"
    assert req.recent_turns_limit == 3

    class _DummyMemoryPort:
        async def read_context(self, request: MemoryReadRequest) -> MemoryReadContext:
            return MemoryReadContext(route=request.route)

        async def record_turn(self, request: MemoryWriteRequest):
            return None

    assert isinstance(_DummyMemoryPort(), ConversationMemoryPort)
    assert TopicCandidate(
        topic_id=uuid4(),
        title="Test",
        similarity_score=0.81,
    ).similarity_score == pytest.approx(0.81)

    write_req = MemoryWriteRequest(
        user_id=uuid4(),
        conversation_id=uuid4(),
        turn_index=1,
        assistant_message_id=uuid4(),
        user_query="Hi",
        assistant_answer="Hello!",
        route_used="snapshot",
    )
    assert write_req.compaction_token_threshold == 4000
    assert write_req.route_used == "snapshot"
