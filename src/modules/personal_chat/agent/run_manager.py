import asyncio
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
import json
import time
from typing import Any
from uuid import UUID

from loguru import logger

from clients.redis_client import redis_client
from core.settings import settings

_MAX_IN_MEMORY_EVENTS = 2_000
_REDIS_STREAM_MAXLEN = 1_000
_REDIS_STREAM_TTL_SEC = 900  # 15 minutes
_COMPLETED_RETENTION_SEC = 300.0  # Keep finished buffer in memory 5 minutes for late re-attach


def format_sse_frame(*, seq: int, event: str, payload: dict[str, Any]) -> str:
    """Serialize a typed event into an SSE wire frame (`id`, `event`, `data`)."""
    encoded = json.dumps(payload, ensure_ascii=False, default=str)
    return f"id: {seq}\nevent: {event}\ndata: {encoded}\n\n"


@dataclass(slots=True)
class BufferedRunEvent:
    """One sequenced event stored in a run's replay buffer / Redis Stream."""

    seq: int
    event: str
    route: str | None
    data: dict[str, Any]

    def to_wire_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "seq": self.seq,
            "event": self.event,
            "data": self.data,
        }
        if self.route is not None:
            payload["route"] = self.route
        return payload

    def to_sse(self) -> str:
        return format_sse_frame(
            seq=self.seq,
            event=self.event,
            payload=self.to_wire_payload(),
        )


@dataclass
class RunHandle:
    """Tracks one detached background agent run and its re-attachable event buffer."""

    run_id: UUID
    owner_user_id: UUID
    conversation_id: UUID
    events: deque[BufferedRunEvent] = field(
        default_factory=lambda: deque(maxlen=_MAX_IN_MEMORY_EVENTS)
    )
    next_seq: int = 1
    finished: bool = False
    finished_at: float | None = None
    final_result: Any = None
    task: asyncio.Task[Any] | None = None
    _notify: asyncio.Condition = field(default_factory=asyncio.Condition)

    @property
    def redis_stream_key(self) -> str:
        return f"chat:run:events:{self.run_id}"

    async def _mirror_event_to_redis(self, item: BufferedRunEvent) -> None:
        client = redis_client()
        if client is None:
            return
        try:
            await client.xadd(
                self.redis_stream_key,
                {
                    "seq": str(item.seq),
                    "payload": json.dumps(
                        item.to_wire_payload(),
                        ensure_ascii=False,
                        default=str,
                    ),
                },
                maxlen=_REDIS_STREAM_MAXLEN,
                approximate=True,
            )
            await client.expire(self.redis_stream_key, _REDIS_STREAM_TTL_SEC)
        except Exception as exc:
            logger.debug(
                "Redis stream mirror skipped for run={} ({}: {}).",
                self.run_id,
                type(exc).__name__,
                exc,
            )

    async def publish(
        self,
        *,
        event: str,
        route: str | None,
        data: dict[str, Any],
    ) -> BufferedRunEvent:
        """Append a sequenced event, wake live SSE readers immediately, and mirror to Redis async."""
        item = BufferedRunEvent(
            seq=self.next_seq,
            event=event,
            route=route,
            data=data,
        )
        self.next_seq += 1
        self.events.append(item)

        # Wake all live SSE subscribers BEFORE any Redis I/O for minimal token TTFT.
        async with self._notify:
            self._notify.notify_all()

        # Best-effort async mirror to Redis Streams for multi-worker / reconnect durability
        if settings.ENABLE_REDIS and redis_client() is not None:
            asyncio.create_task(
                self._mirror_event_to_redis(item),
                name=f"redis-sse-mirror-{self.run_id}-{item.seq}",
            )

        return item

    async def mark_finished(self, final_result: Any = None) -> None:
        self.final_result = final_result
        self.finished = True
        self.finished_at = time.monotonic()
        async with self._notify:
            self._notify.notify_all()

    async def subscribe(
        self,
        *,
        after_seq: int = 0,
        heartbeat_sec: float = 15.0,
    ) -> AsyncIterator[BufferedRunEvent]:
        """Yield missed events (`seq > after_seq`) and live-tail until the run finishes.

        Cancelling or closing this async generator (e.g., when an HTTP client disconnects
        or switches tabs) ONLY detaches this reader—the background worker task keeps running.
        """
        cursor = max(0, int(after_seq))
        while True:
            batch = [ev for ev in self.events if ev.seq > cursor]
            if batch:
                for ev in batch:
                    cursor = ev.seq
                    yield ev
                continue

            if self.finished:
                break

            async with self._notify:
                if any(ev.seq > cursor for ev in self.events) or self.finished:
                    continue
                try:
                    await asyncio.wait_for(self._notify.wait(), timeout=heartbeat_sec)
                except TimeoutError:
                    # Emit lightweight keepalive comment handled by caller if desired, or loop
                    continue


class AgentRunManager:
    """Process-level manager for detached background agent tasks and re-attachable SSE streams."""

    def __init__(self) -> None:
        self._runs: dict[UUID, RunHandle] = {}

    def _evict_expired(self) -> None:
        now = time.monotonic()
        expired = [
            rid
            for rid, handle in self._runs.items()
            if handle.finished
            and handle.finished_at is not None
            and (now - handle.finished_at) > _COMPLETED_RETENTION_SEC
        ]
        for rid in expired:
            self._runs.pop(rid, None)

    def start_run(
        self,
        *,
        run_id: UUID,
        owner_user_id: UUID,
        conversation_id: UUID,
        worker_factory: Callable[[RunHandle], Awaitable[Any]],
    ) -> RunHandle:
        """Spawn a detached `asyncio.Task` whose lifecycle is independent of any HTTP request."""
        self._evict_expired()
        handle = RunHandle(
            run_id=run_id,
            owner_user_id=owner_user_id,
            conversation_id=conversation_id,
        )
        self._runs[run_id] = handle

        async def _runner() -> Any:
            try:
                result = await worker_factory(handle)
                if not handle.finished:
                    await handle.mark_finished(result)
                return result
            except asyncio.CancelledError:
                if not handle.finished:
                    await handle.mark_finished(None)
                raise
            except Exception as exc:
                logger.exception(
                    "Unhandled error in detached agent run={} ({}: {}).",
                    run_id,
                    type(exc).__name__,
                    exc,
                )
                if not handle.finished:
                    await handle.publish(
                        event="error",
                        route=None,
                        data={"message": f"Agent execution failed: {type(exc).__name__}"},
                    )
                    await handle.mark_finished(None)
                return None

        task = asyncio.create_task(_runner(), name=f"agent-run-{run_id}")
        handle.task = task
        return handle

    def get_handle(
        self,
        *,
        run_id: UUID,
        owner_user_id: UUID,
    ) -> RunHandle | None:
        self._evict_expired()
        handle = self._runs.get(run_id)
        if handle is None or handle.owner_user_id != owner_user_id:
            return None
        return handle

    async def subscribe_redis_replay(
        self,
        *,
        run_id: UUID,
        after_seq: int = 0,
    ) -> list[BufferedRunEvent]:
        """Fallback replay from Redis Streams when a completed run was evicted from RAM."""
        if not settings.ENABLE_REDIS:
            return []
        client = redis_client()
        if client is None:
            return []
        try:
            entries = await client.xrange(f"chat:run:events:{run_id}", min="-", max="+")
        except Exception:
            return []

        events: list[BufferedRunEvent] = []
        for _entry_id, fields in entries or []:
            raw_payload = fields.get("payload") or fields.get(b"payload")
            if isinstance(raw_payload, bytes):
                raw_payload = raw_payload.decode("utf-8", errors="ignore")
            if not raw_payload:
                continue
            try:
                parsed = json.loads(raw_payload)
                seq = int(parsed.get("seq", 0))
                if seq <= after_seq:
                    continue
                events.append(
                    BufferedRunEvent(
                        seq=seq,
                        event=str(parsed.get("event") or "token"),
                        route=parsed.get("route"),
                        data=dict(parsed.get("data") or {}),
                    )
                )
            except Exception:
                continue
        return events

    async def await_completion(
        self,
        *,
        run_id: UUID,
        owner_user_id: UUID,
    ) -> Any:
        """Await a detached background run's final result (used by `stream=false` JSON mode)."""
        handle = self.get_handle(run_id=run_id, owner_user_id=owner_user_id)
        if handle is None:
            return None
        if handle.task is not None and not handle.task.done():
            return await asyncio.shield(handle.task)
        return handle.final_result

    async def cancel_run(
        self,
        *,
        run_id: UUID,
        owner_user_id: UUID,
    ) -> bool:
        """Explicitly cancel an in-flight background worker (called ONLY by `/runs/{id}/cancel`)."""
        handle = self.get_handle(run_id=run_id, owner_user_id=owner_user_id)
        if handle is None or handle.task is None or handle.task.done():
            return False
        handle.task.cancel()
        try:
            await handle.task
        except asyncio.CancelledError:
            pass
        return True

    async def shutdown(self) -> None:
        """Gracefully cancel and drain all in-flight detached runs on server shutdown."""
        active_tasks = [
            h.task
            for h in self._runs.values()
            if h.task is not None and not h.task.done()
        ]
        for task in active_tasks:
            task.cancel()
        if active_tasks:
            await asyncio.gather(*active_tasks, return_exceptions=True)
        self._runs.clear()


# Shared singleton managed across FastAPI requests & lifespan shutdown
agent_run_manager = AgentRunManager()


__all__ = [
    "BufferedRunEvent",
    "RunHandle",
    "AgentRunManager",
    "agent_run_manager",
    "format_sse_frame",
]
