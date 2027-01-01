import json
import re
from typing import Any
from uuid import UUID

from loguru import logger
from redis.asyncio import Redis as AsyncRedis
from sqlalchemy.ext.asyncio import AsyncSession

from modules.mcp_server.resources.turn_memory.schema import TurnDetail
from modules.model_memory.personal_chat.repository import PersonalMemoryRepository
from utils.maintain_cache_key import (
    MEMORY_HOT_CACHE_TTL_SEC,
    MaintainCacheKeyUtils,
)

_TURN_INDEX_REF_RE = re.compile(r"^(?:turn[-_#]?|#)?([1-9][0-9]*)$", re.IGNORECASE)


def _turn_redis_key(
    thread_id: str,
    turn_id: str,
    *,
    scope_prefix: str = "memory",
) -> str:
    if scope_prefix == "memory":
        return f"thread:{thread_id}:turn:{turn_id}"
    return f"{scope_prefix}:thread:{thread_id}:turn:{turn_id}"


def _parse_turn_reference(raw_id: str) -> tuple[UUID | None, int | None]:
    """Classify a requested turn identifier as a UUID, a chronological Turn #N index, or neither."""
    cleaned = raw_id.strip()
    try:
        return UUID(cleaned), None
    except ValueError:
        pass

    match = _TURN_INDEX_REF_RE.match(cleaned)
    if match:
        return None, int(match.group(1))
    return None, None


class TurnMemoryRepository:
    """Read-through Redis -> Postgres turn memory access layer for MCP `inspect_prev_turns`."""

    def __init__(
        self,
        redis: AsyncRedis | None = None,
        db: AsyncSession | None = None,
    ):
        self._redis = redis
        self._db = db

    async def get_turns_from_redis(
        self,
        thread_id: str,
        turn_ids: list[str],
        *,
        scope_prefix: str = "memory",
    ) -> dict[str, TurnDetail]:
        """Batch-fetch thread-scoped previous turns from Async Redis."""
        if not turn_ids:
            return {}
        if self._redis is None:
            raise RuntimeError("Redis client was not provided to TurnMemoryRepository.")

        keys = [
            _turn_redis_key(thread_id, tid, scope_prefix=scope_prefix)
            for tid in turn_ids
        ]
        raw_values = await self._redis.mget(keys)

        found: dict[str, TurnDetail] = {}
        for tid, raw in zip(turn_ids, raw_values):
            if raw is None:
                continue
            try:
                data = json.loads(raw) if isinstance(raw, (str, bytes, bytearray)) else raw
                if isinstance(data, dict):
                    data.setdefault("turn_id", tid)
                    found[tid] = TurnDetail.model_validate(data)
            except Exception as exc:
                logger.warning(
                    "Skipping malformed Redis turn payload for thread='%s', turn='%s' (%s: %s).",
                    thread_id,
                    tid,
                    type(exc).__name__,
                    exc,
                )
        return found

    async def get_turns(
        self,
        *,
        thread_id: str,
        turn_ids: list[str],
        owner_user_id: UUID | None = None,
        workspace_id: UUID | None = None,
        scope_type: str = "personal",
    ) -> dict[str, TurnDetail]:
        """Fetch turns from Redis first, then fall back to Postgres on cache misses and re-warm Redis.

        Supports both Personal Chat (`owner_user_id`) and Workspace Chat (`workspace_id`, `scope_type='workspace'`).
        """
        if not turn_ids:
            return {}

        is_workspace = scope_type == "workspace" or workspace_id is not None
        scope_prefix = "ws_memory" if is_workspace else "memory"
        tenant_id = workspace_id if is_workspace else owner_user_id
        has_pg_fallback = self._db is not None and tenant_id is not None

        # Step 1: Hot Redis batch lookup
        found: dict[str, TurnDetail] = {}
        if self._redis is not None:
            try:
                found = await self.get_turns_from_redis(
                    thread_id,
                    turn_ids,
                    scope_prefix=scope_prefix,
                )
            except Exception as exc:
                if not has_pg_fallback:
                    raise
                logger.warning(
                    "Redis turn lookup failed for thread='%s' (%s: %s); falling back to Postgres.",
                    thread_id,
                    type(exc).__name__,
                    exc,
                )
        elif not has_pg_fallback:
            raise RuntimeError("Neither Redis nor Postgres client was provided to TurnMemoryRepository.")

        missed_ids = [tid for tid in turn_ids if tid not in found]
        if not missed_ids or not has_pg_fallback:
            return found

        # Step 2: Validate thread_id as conversation/stream UUID and classify missed references
        try:
            conversation_id = UUID(thread_id)
        except ValueError:
            return found

        lookup_uuids: list[UUID] = []
        uuid_to_req_keys: dict[UUID, list[str]] = {}
        lookup_indices: list[int] = []
        index_to_req_keys: dict[int, list[str]] = {}

        for req_id in missed_ids:
            parsed_uuid, parsed_idx = _parse_turn_reference(req_id)
            if parsed_uuid is not None:
                lookup_uuids.append(parsed_uuid)
                uuid_to_req_keys.setdefault(parsed_uuid, []).append(req_id)
            elif parsed_idx is not None:
                lookup_indices.append(parsed_idx)
                index_to_req_keys.setdefault(parsed_idx, []).append(req_id)

        if not lookup_uuids and not lookup_indices:
            return found

        # Step 3: Strict multi-tenant Postgres read-through query (zero N+1)
        assert self._db is not None and tenant_id is not None
        if is_workspace:
            from modules.model_memory.workspace_chat.repository import (
                WorkspaceMemoryRepository,
            )

            pg_repo: Any = WorkspaceMemoryRepository(self._db)
        else:
            pg_repo = PersonalMemoryRepository(self._db)

        pg_turns = await pg_repo.get_turn_details_by_ids_or_indices(
            owner_user_id=tenant_id,
            conversation_id=conversation_id,
            turn_ids=lookup_uuids or None,
            turn_indices=lookup_indices or None,
        )
        if not pg_turns:
            return found

        # Step 4: Merge hits and re-warm Redis under canonical turn_id keys (24h TTL)
        rewarm_payloads: list[dict] = []
        seen_canonical_ids: set[str] = set()

        for item in pg_turns:
            detail = TurnDetail(
                turn_id=item.turn_id,
                turn_index=item.turn_index,
                user_query=item.user_query,
                assistant_answer=item.assistant_answer,
                action_trace=(
                    item.action_trace.model_dump(mode="json")
                    if item.action_trace is not None
                    else None
                ),
                summary=item.summary,
            )
            try:
                canonical_uuid = UUID(item.turn_id)
            except ValueError:
                canonical_uuid = None

            if canonical_uuid is not None:
                for req_key in uuid_to_req_keys.get(canonical_uuid, ()):
                    found[req_key] = detail
            if item.assistant_message_id is not None:
                for req_key in uuid_to_req_keys.get(item.assistant_message_id, ()):
                    found[req_key] = detail
            for req_key in index_to_req_keys.get(item.turn_index, ()):
                found[req_key] = detail

            if item.turn_id not in seen_canonical_ids:
                seen_canonical_ids.add(item.turn_id)
                rewarm_payloads.append(detail.model_dump(mode="json"))

        if rewarm_payloads and self._redis is not None:
            await self._rewarm_redis(
                thread_id,
                rewarm_payloads,
                scope_prefix=scope_prefix,
            )

        return found

    async def _rewarm_redis(
        self,
        thread_id: str,
        turn_payloads: list[dict],
        ttl_sec: int = MEMORY_HOT_CACHE_TTL_SEC,
        *,
        scope_prefix: str = "memory",
    ) -> None:
        """Re-warm Redis cache for Postgres fallback hits without failing the read path."""
        if self._redis is None or not turn_payloads:
            return
        try:
            if hasattr(self._redis, "pipeline"):
                cache_utils = MaintainCacheKeyUtils(async_cache=self._redis)
                await cache_utils.cache_memory_turn_details(
                    conversation_id=thread_id,
                    turns=turn_payloads,
                    ttl_sec=ttl_sec,
                    scope_prefix=scope_prefix,
                )
            else:
                for payload in turn_payloads:
                    tid = payload.get("turn_id")
                    if tid:
                        await self._redis.set(
                            _turn_redis_key(thread_id, str(tid), scope_prefix=scope_prefix),
                            json.dumps(payload, default=str),
                            ex=ttl_sec,
                        )
        except Exception as exc:
            logger.warning(
                "Failed to re-warm Redis turns for thread='%s' (%s: %s).",
                thread_id,
                type(exc).__name__,
                exc,
            )
