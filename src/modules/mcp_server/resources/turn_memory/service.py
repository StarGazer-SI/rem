from fastmcp.dependencies import Depends, Shared
from redis.asyncio import Redis as AsyncRedis
from sqlalchemy.ext.asyncio import AsyncSession

from modules.mcp_server.dependencies import (
    get_memory_guardrail,
    get_optional_db_session,
    get_redis_client,
    get_tool_request_scope,
)
from modules.mcp_server.schema import ToolRequestScope
from modules.mcp_server.resources.turn_memory.guardrail import MemoryGuardrail
from modules.mcp_server.resources.turn_memory.repository import TurnMemoryRepository
from modules.mcp_server.resources.turn_memory.schema import InspectPrevTurnsResponse, TurnDetail


class TurnMemoryService:
    """Business logic and guardrail enforcement layer for thread-isolated turn inspection."""

    def __init__(
        self,
        repo: TurnMemoryRepository,
        memory_guardrail: MemoryGuardrail | None = None,
        scope: ToolRequestScope | None = None,
    ):
        self._repo = repo
        self._memory_guardrail = memory_guardrail
        self._scope = scope

    async def inspect_prev_turns(
        self,
        turn_ids: list[str],
        thread_id: str | None = None,
    ) -> InspectPrevTurnsResponse:
        """Fetch stored details for specific previous turn IDs or Turn #N refs within the active thread."""
        guardrail = self._memory_guardrail or MemoryGuardrail()
        validated = guardrail.validate(
            turn_ids=turn_ids,
            thread_id=thread_id,
            scope=self._scope,
        )

        # Owner/workspace identity is derived strictly from server-injected ToolRequestScope
        owner_user_id = self._scope.user_id if self._scope is not None else None
        workspace_id = (
            self._scope.workspace_id if self._scope is not None else None
        )
        scope_type = (
            self._scope.scope_type if self._scope is not None else "personal"
        )

        if scope_type == "workspace" or workspace_id is not None:
            found_by_id = await self._repo.get_turns(
                thread_id=validated.thread_id,
                turn_ids=validated.turn_ids,
                owner_user_id=owner_user_id,
                workspace_id=workspace_id,
                scope_type="workspace",
            )
        else:
            found_by_id = await self._repo.get_turns(
                thread_id=validated.thread_id,
                turn_ids=validated.turn_ids,
                owner_user_id=owner_user_id,
            )

        turns: list[TurnDetail] = []
        seen_turn_ids: set[str] = set()
        missing: list[str] = []

        for req_id in validated.turn_ids:
            detail = found_by_id.get(req_id)
            if detail is None:
                missing.append(req_id)
                continue
            if detail.turn_id not in seen_turn_ids:
                seen_turn_ids.add(detail.turn_id)
                turns.append(detail)

        return InspectPrevTurnsResponse(
            thread_id=validated.thread_id,
            turns=turns,
            missing_turn_ids=missing,
        )


def get_memory_service(
    redis: AsyncRedis = Depends(get_redis_client),
    db: AsyncSession | None = Depends(get_optional_db_session),
    memory_guardrail: MemoryGuardrail = Shared(get_memory_guardrail),
    scope: ToolRequestScope | None = Depends(get_tool_request_scope),
) -> TurnMemoryService:
    """DI provider wiring TurnMemoryService with Redis -> Postgres read-through fallback."""
    repo = TurnMemoryRepository(redis=redis, db=db)
    return TurnMemoryService(
        repo=repo,
        memory_guardrail=memory_guardrail,
        scope=scope,
    )
