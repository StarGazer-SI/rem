from typing import TypedDict
from unittest.mock import AsyncMock, MagicMock, patch

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
import pytest

from clients import langgraph_checkpointer as cp_mod
from clients.langgraph_checkpointer import (
    ThreadedPostgresSaver,
    close_langgraph_checkpointer,
    get_langgraph_checkpointer,
    init_langgraph_checkpointer,
    is_postgres_checkpointer_active,
    set_langgraph_checkpointer,
)
from core.settings import parse_psycopg_dsn
from modules.router.guardrails.stagnation import (
    StagnationStatus,
    StagnationTracker,
    canonical_hash,
    normalize_error_signature,
)


def test_parse_psycopg_dsn_normalizes_schemes_and_strips_sqlalchemy_params() -> None:
    raw = (
        "postgresql+asyncpg://user:pass@db.example.com:6543/appdb"
        "?schema=public&pgbouncer=true&sslmode=require&application_name=rem"
    )
    dsn = parse_psycopg_dsn(raw)
    assert dsn.startswith("postgresql://user:pass@db.example.com:6543/appdb?")
    assert "sslmode=require" in dsn
    assert "application_name=rem" in dsn
    assert "schema=" not in dsn
    assert "pgbouncer=" not in dsn

    assert parse_psycopg_dsn("postgres://u:p@localhost:5432/db") == (
        "postgresql://u:p@localhost:5432/db"
    )
    assert parse_psycopg_dsn("postgresql+psycopg://u:p@localhost:5432/db") == (
        "postgresql://u:p@localhost:5432/db"
    )


def test_stagnation_warns_at_two_and_blocks_at_three_identical_calls() -> None:
    tracker = StagnationTracker(
        warn_threshold=2,
        block_threshold=3,
        soft_cycle_checkpoint=40,
    )

    # First call -> OK
    v1 = tracker.record_and_evaluate(
        actor_id="child_t1",
        action_type="tool_call",
        target_name="search_document_chunks",
        arguments={"query": "Q3   revenue", "top_k": 5},
        success=True,
        output={"chunks": []},
    )
    assert v1.status == StagnationStatus.OK
    assert v1.warning_prompt is None

    # Second call with semantically identical args (different key order & spacing) -> WARN
    v2 = tracker.record_and_evaluate(
        actor_id="child_t1",
        action_type="tool_call",
        target_name="search_document_chunks",
        arguments={"top_k": 5, "query": " Q3 revenue "},
        success=True,
        output={"chunks": []},
    )
    assert v2.status == StagnationStatus.WARN_REPETITIVE
    assert v2.repeat_count == 2
    assert v2.warning_prompt is not None
    assert "STAGNATION ALERT" in v2.warning_prompt
    assert "search_document_chunks" in v2.warning_prompt
    assert "child_t1" in v2.warning_prompt

    # Third identical call -> BLOCKED_STAGNANT
    v3 = tracker.record_and_evaluate(
        actor_id="child_t1",
        action_type="tool_call",
        target_name="search_document_chunks",
        arguments={"query": "Q3 revenue", "top_k": 5},
        success=True,
        output={"chunks": []},
    )
    assert v3.status == StagnationStatus.BLOCKED_STAGNANT
    assert v3.repeat_count == 3
    assert v3.blocker_reason is not None
    assert "infinite loop" in v3.blocker_reason.lower()


def test_stagnation_allows_many_distinct_progressing_tool_calls_without_false_positives() -> None:
    tracker = StagnationTracker(
        warn_threshold=2,
        block_threshold=3,
        soft_cycle_checkpoint=40,
    )

    # 15 distinct tool invocations (far above old max_tool_calls=3 / max_steps=5)
    for i in range(15):
        verdict = tracker.record_and_evaluate(
            actor_id="multi_step",
            action_type="tool_call",
            target_name="run_duckdb_sql",
            arguments={"sql": f"SELECT SUM(amount) FROM sales WHERE month = {i + 1}"},
            success=True,
            output={"sum": (i + 1) * 100},
        )
        assert verdict.status == StagnationStatus.OK


def test_stagnation_detects_identical_consecutive_errors_and_oscillation() -> None:
    tracker = StagnationTracker(
        warn_threshold=2,
        block_threshold=3,
        soft_cycle_checkpoint=40,
    )

    # Even with different query strings and different UUIDs in error message, same error repeats
    e1 = tracker.record_and_evaluate(
        actor_id="child_sql",
        action_type="tool_call",
        target_name="run_duckdb_sql",
        arguments={"sql": "SELECT * FROM missing_v1"},
        success=False,
        error="Catalog Error for req 11111111-2222-3333-4444-555555555555: Table does not exist",
    )
    assert e1.status == StagnationStatus.OK

    e2 = tracker.record_and_evaluate(
        actor_id="child_sql",
        action_type="tool_call",
        target_name="run_duckdb_sql",
        arguments={"sql": "SELECT * FROM missing_v2"},
        success=False,
        error="Catalog Error for req aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee: Table does not exist",
    )
    assert e2.status == StagnationStatus.WARN_REPETITIVE
    assert e2.reason == "identical_error_repeat"

    e3 = tracker.record_and_evaluate(
        actor_id="child_sql",
        action_type="tool_call",
        target_name="run_duckdb_sql",
        arguments={"sql": "SELECT * FROM missing_v3"},
        success=False,
        error="Catalog Error for req 99999999-8888-7777-6666-555555555555: Table does not exist",
    )
    assert e3.status == StagnationStatus.BLOCKED_STAGNANT
    assert e3.reason == "identical_error_repeat"

    # Separate actor (supervisor) is isolated and catches zero-progress verify oscillation
    assert normalize_error_signature("err 11111111-2222-3333-4444-555555555555") == "err <uuid>"
    assert canonical_hash({"b": 2, "a": 1}) == canonical_hash({"a": 1, "b": 2})

    s1 = tracker.record_and_evaluate(
        actor_id="supervisor",
        action_type="verify_retry",
        target_name="supervisor_verify",
        arguments={"attempt": 1},
        output={"evidence_hash": "unchanged"},
    )
    s2 = tracker.record_and_evaluate(
        actor_id="supervisor",
        action_type="verify_retry",
        target_name="supervisor_verify",
        arguments={"attempt": 2},
        output={"evidence_hash": "unchanged"},
    )
    s3 = tracker.record_and_evaluate(
        actor_id="supervisor",
        action_type="verify_retry",
        target_name="supervisor_verify",
        arguments={"attempt": 3},
        output={"evidence_hash": "unchanged"},
    )
    assert s1.status == StagnationStatus.OK
    assert s2.status == StagnationStatus.WARN_REPETITIVE
    assert s2.reason == "zero_progress_oscillation"
    assert s3.status == StagnationStatus.BLOCKED_STAGNANT


def test_stagnation_soft_checkpoint_resume_and_json_roundtrip() -> None:
    tracker = StagnationTracker(
        warn_threshold=2,
        block_threshold=3,
        soft_cycle_checkpoint=5,
    )

    statuses = []
    for i in range(5):
        v = tracker.record_and_evaluate(
            actor_id="child_big_job",
            action_type="tool_call",
            target_name="fetch_page",
            arguments={"page": i + 1},
            success=True,
            output={"items": [i + 1]},
        )
        statuses.append(v.status)

    assert statuses[:-1] == [StagnationStatus.OK] * 4
    assert statuses[-1] == StagnationStatus.SOFT_CHECKPOINT

    # Serialize/deserialize (proving Postgres checkpoint state compatibility)
    restored = StagnationTracker.model_validate_json(tracker.model_dump_json())
    restored.acknowledge_checkpoint_resume("child_big_job")

    v_after_resume = restored.record_and_evaluate(
        actor_id="child_big_job",
        action_type="tool_call",
        target_name="fetch_page",
        arguments={"page": 6},
        success=True,
        output={"items": [6]},
    )
    assert v_after_resume.status == StagnationStatus.OK


@pytest.mark.asyncio
async def test_checkpointer_offline_fallback_and_init_paths() -> None:
    set_langgraph_checkpointer(None)
    assert is_postgres_checkpointer_active() is False
    fallback = get_langgraph_checkpointer()
    assert isinstance(fallback, InMemorySaver)

    # 1. Non-Windows / SelectorEventLoop -> AsyncConnectionPool + AsyncPostgresSaver
    fake_apool = MagicMock()
    fake_apool.open = AsyncMock()
    fake_apool.close = AsyncMock()
    fake_asaver = MagicMock()
    fake_asaver.setup = AsyncMock()

    with (
        patch.object(cp_mod, "_is_windows_proactor_loop", return_value=False),
        patch.object(cp_mod, "AsyncConnectionPool", return_value=fake_apool) as mock_apool_cls,
        patch.object(cp_mod, "AsyncPostgresSaver", return_value=fake_asaver) as mock_asaver_cls,
    ):
        saver = await init_langgraph_checkpointer("postgresql+asyncpg://u:p@localhost:5432/db")
        assert saver is fake_asaver
        assert is_postgres_checkpointer_active() is True
        mock_apool_cls.assert_called_once()
        fake_apool.open.assert_awaited_once_with(wait=True)
        mock_asaver_cls.assert_called_once_with(fake_apool)
        fake_asaver.setup.assert_awaited_once()
        await close_langgraph_checkpointer()
        fake_apool.close.assert_awaited_once()
        assert is_postgres_checkpointer_active() is False

    # 2. Windows ProactorEventLoop -> ConnectionPool + ThreadedPostgresSaver
    fake_spool = MagicMock()
    fake_spool.open = MagicMock()
    fake_spool.close = MagicMock()
    fake_inner_saver = MagicMock()
    fake_inner_saver.serde = InMemorySaver().serde
    fake_inner_saver.setup = MagicMock()
    fake_inner_saver.get_tuple = MagicMock(return_value=None)

    with (
        patch.object(cp_mod, "_is_windows_proactor_loop", return_value=True),
        patch.object(cp_mod, "ConnectionPool", return_value=fake_spool) as mock_spool_cls,
        patch.object(cp_mod, "PostgresSaver", return_value=fake_inner_saver),
    ):
        saver = await init_langgraph_checkpointer("postgresql+asyncpg://u:p@localhost:5432/db")
        assert isinstance(saver, ThreadedPostgresSaver)
        mock_spool_cls.assert_called_once()
        fake_spool.open.assert_called_once_with(True)
        fake_inner_saver.setup.assert_called_once()
        assert await saver.aget_tuple({"configurable": {"thread_id": "t1"}}) is None
        fake_inner_saver.get_tuple.assert_called_once()
        await close_langgraph_checkpointer()
        fake_spool.close.assert_called_once()


@pytest.mark.asyncio
async def test_langgraph_checkpoint_resumes_exact_node_after_error_and_interrupt() -> None:
    """Verify LangGraph checkpointing resumes from step 2 without re-running step 1."""

    class _DemoState(TypedDict, total=False):
        step1_runs: int
        step2_runs: int
        approved: bool
        result: str

    fail_once = {"should_fail": True}
    counters = {"step1": 0, "step2": 0}

    def step_one(state: _DemoState) -> dict:
        counters["step1"] += 1
        return {"step1_runs": counters["step1"]}

    def step_two(state: _DemoState) -> dict:
        counters["step2"] += 1
        if fail_once["should_fail"]:
            fail_once["should_fail"] = False
            raise RuntimeError("Transient MCP outage")
        decision = interrupt({"action": "send_email"})
        return {
            "step2_runs": counters["step2"],
            "approved": bool(decision.get("approved")),
            "result": "done",
        }

    g = StateGraph(_DemoState)
    g.add_node("step_one", step_one)
    g.add_node("step_two", step_two)
    g.add_edge(START, "step_one")
    g.add_edge("step_one", "step_two")
    g.add_edge("step_two", END)

    checkpointer = InMemorySaver()
    compiled = g.compile(checkpointer=checkpointer)
    cfg = {"configurable": {"thread_id": "run-exact-resume-1"}}

    # Run 1: step_one succeeds and checkpoints; step_two crashes!
    with pytest.raises(RuntimeError, match="Transient MCP outage"):
        await compiled.ainvoke({}, config=cfg)

    assert counters["step1"] == 1
    assert counters["step2"] == 1

    # Run 2: Resume from exact failed node (None input) -> step_one is NOT re-executed,
    # step_two reaches native interrupt() and pauses cleanly!
    paused = await compiled.ainvoke(None, config=cfg)
    assert counters["step1"] == 1  # NEVER re-ran!
    assert counters["step2"] == 2
    assert "__interrupt__" in paused

    # Run 3: Resume native interrupt() via Command(resume=...) -> completes cleanly!
    final = await compiled.ainvoke(Command(resume={"approved": True}), config=cfg)
    assert counters["step1"] == 1  # STILL never re-ran!
    assert final["approved"] is True
    assert final["result"] == "done"
