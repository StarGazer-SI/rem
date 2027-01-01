import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from modules.mcp_server.context import tool_request_scope
from modules.mcp_server.exceptions import GuardrailError
from modules.mcp_server.schema import ToolRequestScope
from modules.mcp_server.server import mcp
from modules.mcp_server.resources.turn_memory import (
    InspectPrevTurnsResponse,
    MemoryGuardrail,
    TurnDetail,
    TurnMemoryRepository,
    TurnMemoryService,
)
from modules.model_memory.shared.schema import MemoryTurnSummary
from utils.maintain_cache_key import MEMORY_HOT_CACHE_TTL_SEC


@pytest.mark.anyio
class TestInspectPrevTurnsService:
    async def test_returns_found_turns_and_missing_ids_in_order(
        self, mock_redis_client: SimpleNamespace
    ) -> None:
        mock_redis_client.store["thread:thread-1:turn:turn-4"] = json.dumps(
            {
                "turn_id": "turn-4",
                "turn_index": 4,
                "user_query": "Why did APAC dip in Q2?",
                "assistant_answer": "APAC dipped 12% due to Singapore shipping delays.",
                "summary": "Explained Q2 APAC dip (-12%) from Singapore delays.",
            }
        )
        # Malformed payload should be skipped gracefully rather than crashing
        mock_redis_client.store["thread:thread-1:turn:turn-bad"] = "{not-valid-json"

        scope = ToolRequestScope(user_id=uuid4(), thread_id="thread-1")
        service = TurnMemoryService(
            repo=TurnMemoryRepository(redis=mock_redis_client),
            memory_guardrail=MemoryGuardrail(max_turns=3),
            scope=scope,
        )

        res = await service.inspect_prev_turns(
            turn_ids=["turn-4", "turn-99", "turn-bad"]
        )

        assert isinstance(res, InspectPrevTurnsResponse)
        assert res.thread_id == "thread-1"
        assert len(res.turns) == 1
        assert res.turns[0] == TurnDetail(
            turn_id="turn-4",
            turn_index=4,
            user_query="Why did APAC dip in Q2?",
            assistant_answer="APAC dipped 12% due to Singapore shipping delays.",
            summary="Explained Q2 APAC dip (-12%) from Singapore delays.",
        )
        assert res.missing_turn_ids == ["turn-99", "turn-bad"]
        mock_redis_client.mget.assert_awaited_once_with(
            [
                "thread:thread-1:turn:turn-4",
                "thread:thread-1:turn:turn-99",
                "thread:thread-1:turn:turn-bad",
            ]
        )

    async def test_blocks_cross_thread_access(
        self, mock_redis_client: SimpleNamespace
    ) -> None:
        user_id = uuid4()
        scope = ToolRequestScope(user_id=user_id, thread_id="thread-owner")
        service = TurnMemoryService(
            repo=TurnMemoryRepository(redis=mock_redis_client),
            memory_guardrail=MemoryGuardrail(),
            scope=scope,
        )

        with pytest.raises(GuardrailError, match="Cross-thread"):
            await service.inspect_prev_turns(
                turn_ids=["turn-1"],
                thread_id="thread-other",
            )


@pytest.mark.anyio
class TestInspectPrevTurnsMCPTool:
    async def test_tool_registered_and_executes_end_to_end(
        self, mock_redis_client: SimpleNamespace
    ) -> None:
        mock_redis_client.store["thread:thread-7:turn:turn-2"] = json.dumps(
            {
                "turn_id": "turn-2",
                "turn_index": 2,
                "user_query": "Which table holds Q3 sales?",
                "assistant_answer": "Use regional_sales_q3.",
            }
        )

        async with Client(mcp) as client:
            tools = {t.name: t for t in await client.list_tools()}
            assert "inspect_prev_turns" in tools
            tool = tools["inspect_prev_turns"]
            assert "single_step" not in (tool.description or "").lower()
            assert tool.output_schema is not None
            tags = set((tool.meta or {}).get("fastmcp", {}).get("tags", []))
            assert {"single_step", "multi_step", "agentic"}.issubset(tags)

            async with tool_request_scope(
                ToolRequestScope(user_id=uuid4(), thread_id="thread-7")
            ):
                result = await client.call_tool(
                    "inspect_prev_turns",
                    {"turn_ids": ["turn-2", "turn-missing"]},
                )

        parsed = InspectPrevTurnsResponse.model_validate(result.structured_content)
        assert parsed.thread_id == "thread-7"
        assert len(parsed.turns) == 1
        assert parsed.turns[0].turn_id == "turn-2"
        assert parsed.turns[0].assistant_answer == "Use regional_sales_q3."
        assert parsed.missing_turn_ids == ["turn-missing"]

    async def test_tool_blocks_cross_thread_spoofing_in_scope(
        self, mock_redis_client: SimpleNamespace
    ) -> None:
        async with Client(mcp) as client:
            async with tool_request_scope(
                ToolRequestScope(user_id=uuid4(), thread_id="thread-a")
            ):
                with pytest.raises(ToolError, match="Cross-thread"):
                    await client.call_tool(
                        "inspect_prev_turns",
                        {"turn_ids": ["turn-1"], "thread_id": "thread-b"},
                    )



@pytest.mark.anyio
class TestInspectPrevTurnsPostgresFallback:
    async def test_redis_hit_skips_postgres_query(
        self,
        mock_redis_client: SimpleNamespace,
    ) -> None:
        user_id = uuid4()
        conv_id = uuid4()
        turn_uuid = str(uuid4())
        mock_redis_client.store[f"thread:{conv_id}:turn:{turn_uuid}"] = json.dumps(
            {
                "turn_id": turn_uuid,
                "turn_index": 2,
                "user_query": "Check TTL?",
                "assistant_answer": "24 hours.",
            }
        )
        fake_db = SimpleNamespace()
        scope = ToolRequestScope(user_id=user_id, thread_id=str(conv_id))
        service = TurnMemoryService(
            repo=TurnMemoryRepository(redis=mock_redis_client, db=fake_db),
            memory_guardrail=MemoryGuardrail(max_turns=3),
            scope=scope,
        )

        with patch(
            "modules.mcp_server.resources.turn_memory.repository.PersonalMemoryRepository.get_turn_details_by_ids_or_indices",
            new=AsyncMock(),
        ) as mock_pg_fetch:
            res = await service.inspect_prev_turns(turn_ids=[turn_uuid])

        assert len(res.turns) == 1
        assert res.turns[0].turn_id == turn_uuid
        assert res.missing_turn_ids == []
        mock_pg_fetch.assert_not_awaited()

    async def test_redis_miss_falls_back_to_postgres_rewarms_redis_and_resolves_turn_index(
        self,
        mock_redis_client: SimpleNamespace,
    ) -> None:
        user_id = uuid4()
        conv_id = uuid4()
        turn_4_id = uuid4()
        turn_7_id = uuid4()
        fake_db = SimpleNamespace()

        pg_rows = [
            MemoryTurnSummary(
                turn_id=str(turn_4_id),
                turn_index=4,
                summary="Turn #4 locked Redis TTL at 90s.",
                user_query="What lock TTL should we use?",
                assistant_answer="Use NX EX 90.",
            ),
            MemoryTurnSummary(
                turn_id=str(turn_7_id),
                turn_index=7,
                summary="Turn #7 approved Alembic migration.",
                user_query="Approve migration?",
                assistant_answer="Approved.",
            ),
        ]

        scope = ToolRequestScope(user_id=user_id, thread_id=str(conv_id))
        service = TurnMemoryService(
            repo=TurnMemoryRepository(redis=mock_redis_client, db=fake_db),
            memory_guardrail=MemoryGuardrail(max_turns=3),
            scope=scope,
        )

        with patch(
            "modules.mcp_server.resources.turn_memory.repository.PersonalMemoryRepository.get_turn_details_by_ids_or_indices",
            new=AsyncMock(return_value=pg_rows),
        ) as mock_pg_fetch:
            res = await service.inspect_prev_turns(
                turn_ids=["turn_4", str(turn_7_id), "99"]
            )

        assert res.thread_id == str(conv_id)
        assert [t.turn_id for t in res.turns] == [str(turn_4_id), str(turn_7_id)]
        assert res.turns[0].turn_index == 4
        assert res.turns[0].assistant_answer == "Use NX EX 90."
        assert res.missing_turn_ids == ["99"]

        # Strict tenant scoping: owner_user_id and conversation_id come strictly from ToolRequestScope
        pg_kwargs = mock_pg_fetch.call_args.kwargs
        assert pg_kwargs["owner_user_id"] == user_id
        assert pg_kwargs["conversation_id"] == conv_id
        assert pg_kwargs["turn_ids"] == [turn_7_id]
        assert pg_kwargs["turn_indices"] == [4, 99]

        # Redis re-warmed under canonical turn UUID keys with 24h TTL
        key_4 = f"thread:{conv_id}:turn:{turn_4_id}"
        key_7 = f"thread:{conv_id}:turn:{turn_7_id}"
        assert key_4 in mock_redis_client.store
        assert key_7 in mock_redis_client.store
        assert await mock_redis_client.ttl(key_4) == MEMORY_HOT_CACHE_TTL_SEC

    async def test_deduplicates_alias_turn_references_and_handles_redis_error_via_postgres(
        self,
        mock_redis_client: SimpleNamespace,
    ) -> None:
        user_id = uuid4()
        conv_id = uuid4()
        turn_4_id = uuid4()
        fake_db = SimpleNamespace()

        mock_redis_client.mget.side_effect = ConnectionError("redis down")
        pg_rows = [
            MemoryTurnSummary(
                turn_id=str(turn_4_id),
                turn_index=4,
                summary="Turn #4 detail",
                user_query="Q4",
                assistant_answer="A4",
            )
        ]

        scope = ToolRequestScope(user_id=user_id, thread_id=str(conv_id))
        service = TurnMemoryService(
            repo=TurnMemoryRepository(redis=mock_redis_client, db=fake_db),
            memory_guardrail=MemoryGuardrail(max_turns=3),
            scope=scope,
        )

        with patch(
            "modules.mcp_server.resources.turn_memory.repository.PersonalMemoryRepository.get_turn_details_by_ids_or_indices",
            new=AsyncMock(return_value=pg_rows),
        ):
            res = await service.inspect_prev_turns(turn_ids=["4", "#4", "turn_4"])

        assert len(res.turns) == 1
        assert res.turns[0].turn_id == str(turn_4_id)
        assert res.missing_turn_ids == []

    async def test_mcp_tool_uses_optional_postgres_fallback_end_to_end(
        self,
        mock_redis_client: SimpleNamespace,
        mock_postgres_client: SimpleNamespace,
    ) -> None:
        user_id = uuid4()
        conv_id = uuid4()
        turn_4_id = uuid4()

        pg_rows = [
            MemoryTurnSummary(
                turn_id=str(turn_4_id),
                turn_index=4,
                summary="Turn #4 resolved from Postgres after Redis TTL expiry.",
                user_query="What was our Q4 target?",
                assistant_answer="$1.2M ARR.",
            )
        ]

        with patch(
            "modules.mcp_server.resources.turn_memory.repository.PersonalMemoryRepository.get_turn_details_by_ids_or_indices",
            new=AsyncMock(return_value=pg_rows),
        ) as mock_pg_fetch:
            async with Client(mcp) as client:
                async with tool_request_scope(
                    ToolRequestScope(user_id=user_id, thread_id=str(conv_id))
                ):
                    result = await client.call_tool(
                        "inspect_prev_turns",
                        {"turn_ids": ["4"]},
                    )

        parsed = InspectPrevTurnsResponse.model_validate(result.structured_content)
        assert parsed.thread_id == str(conv_id)
        assert len(parsed.turns) == 1
        assert parsed.turns[0].turn_id == str(turn_4_id)
        assert parsed.turns[0].assistant_answer == "$1.2M ARR."
        assert parsed.missing_turn_ids == []
        assert mock_pg_fetch.call_args.kwargs["owner_user_id"] == user_id
        assert mock_pg_fetch.call_args.kwargs["conversation_id"] == conv_id
