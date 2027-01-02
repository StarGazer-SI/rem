"""WebSocket room hub and serialized per-stream AI run queue for Workspace Chat.

Follows the proven pattern from ``modules.coworkspace.realtime``:
- Reuses ``authenticate_cowork_websocket`` for JWT + Redis session validation.
- Broadcasts live human messages, AI ``RouterStreamEvent`` frames, presence, typing,
  and HIL events to all connected peers in a channel/thread room.
- Runs 100% in-memory locally (`ENABLE_REDIS=False`) and automatically bridges multi-worker
  deployments via Redis Pub/Sub when `ENABLE_REDIS=True`.
- Enforces **strict FIFO serialization of 1 active AI run per channel/thread** so multiple
  teammate triggers queue cleanly while human-to-human messages flow uninterrupted.
"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
import json
import time
from typing import Any
from uuid import UUID, uuid4

from fastapi import WebSocket
from loguru import logger

from clients.redis_client import redis_client
from core.settings import settings
from modules.coworkspace.realtime import authenticate_cowork_websocket
from modules.personal_chat.agent.run_manager import RunHandle

_NODE_ID = uuid4().hex[:12]
_COMPLETED_RUN_RETENTION_SEC = 300.0


@dataclass(slots=True)
class WorkspacePeer:
    """Single active WebSocket client connected to a Workspace channel room."""

    websocket: WebSocket
    user_id: UUID
    client_id: str
    display_name: str | None = None

    def to_presence_dict(self) -> dict[str, Any]:
        return {
            "clientId": self.client_id,
            "userId": str(self.user_id),
            "displayName": self.display_name,
        }


@dataclass
class _SerializedStreamQueue:
    """FIFO queue guaranteeing at most 1 active AI run per channel/thread stream."""

    pending: deque[Callable[[], Awaitable[Any]]] = field(default_factory=deque)
    worker_task: asyncio.Task[None] | None = None
    active: bool = False


@dataclass
class _WorkspaceRunEntry:
    """Tracks a re-attachable SSE RunHandle scoped to a workspace channel/thread."""

    workspace_id: UUID
    channel_id: UUID
    thread_id: UUID | None
    handle: RunHandle
    active_task: asyncio.Task[Any] | None = None
    cancelled: bool = False


class WorkspaceRealtimeHub:
    """Environment-agnostic WebSocket room hub + serialized per-stream AI run coordinator + SSE run streams."""

    def __init__(self) -> None:
        self._rooms: dict[UUID, dict[str, WorkspacePeer]] = {}
        self._pubsub_tasks: dict[UUID, asyncio.Task[None]] = {}
        self._stream_queues: dict[UUID, _SerializedStreamQueue] = {}
        self._room_seqs: dict[UUID, int] = {}
        self._run_entries: dict[UUID, _WorkspaceRunEntry] = {}

    @staticmethod
    def _pubsub_channel(channel_id: UUID) -> str:
        return f"ws_chat:room:{channel_id}"

    def next_seq(self, room_id: UUID) -> int:
        seq = self._room_seqs.get(room_id, 0) + 1
        self._room_seqs[room_id] = seq
        return seq

    def list_presence(self, channel_id: UUID) -> list[dict[str, Any]]:
        peers = self._rooms.get(channel_id, {})
        return [peer.to_presence_dict() for peer in peers.values()]

    async def connect(
        self,
        *,
        channel_id: UUID,
        websocket: WebSocket,
        user_id: UUID,
        display_name: str | None = None,
        client_id: str | None = None,
    ) -> WorkspacePeer:
        await websocket.accept()
        cid = client_id or uuid4().hex[:12]
        peer = WorkspacePeer(
            websocket=websocket,
            user_id=user_id,
            client_id=cid,
            display_name=display_name,
        )
        room = self._rooms.setdefault(channel_id, {})
        room[cid] = peer
        self._ensure_pubsub_listener(channel_id)
        return peer

    async def disconnect(self, *, channel_id: UUID, client_id: str) -> None:
        room = self._rooms.get(channel_id)
        if room is None:
            return
        room.pop(client_id, None)
        if not room:
            self._rooms.pop(channel_id, None)
            task = self._pubsub_tasks.pop(channel_id, None)
            if task is not None and not task.done():
                task.cancel()

    async def broadcast_json(
        self,
        channel_id: UUID,
        payload: dict[str, Any],
        *,
        exclude_client_id: str | None = None,
        publish_redis: bool = True,
    ) -> None:
        """Broadcast a JSON event to all local peers in `channel_id` and mirror via Redis Pub/Sub."""
        seq = payload.get("seq")
        if seq is None:
            payload = {**payload, "seq": self.next_seq(channel_id)}
        encoded = json.dumps(payload, ensure_ascii=False, default=str)

        await self._send_local(channel_id, encoded, exclude_client_id=exclude_client_id)

        if publish_redis and settings.ENABLE_REDIS:
            cache = redis_client()
            if cache is not None:
                envelope = json.dumps(
                    {
                        "node": _NODE_ID,
                        "exclude": exclude_client_id,
                        "payload": payload,
                    },
                    ensure_ascii=False,
                    default=str,
                )
                try:
                    await cache.publish(self._pubsub_channel(channel_id), envelope)
                except Exception as exc:
                    logger.debug(
                        "Workspace WS Redis publish skipped for channel={} ({}: {}).",
                        channel_id,
                        type(exc).__name__,
                        exc,
                    )

    async def _send_local(
        self,
        channel_id: UUID,
        encoded_json: str,
        *,
        exclude_client_id: str | None = None,
    ) -> None:
        room = self._rooms.get(channel_id)
        if not room:
            return
        stale: list[str] = []
        for cid, peer in list(room.items()):
            if exclude_client_id and cid == exclude_client_id:
                continue
            try:
                await peer.websocket.send_text(encoded_json)
            except Exception:
                stale.append(cid)
        for cid in stale:
            room.pop(cid, None)

    def _ensure_pubsub_listener(self, channel_id: UUID) -> None:
        if not settings.ENABLE_REDIS:
            return
        if channel_id in self._pubsub_tasks and not self._pubsub_tasks[channel_id].done():
            return
        cache = redis_client()
        if cache is None or not hasattr(cache, "pubsub"):
            return

        async def _listener() -> None:
            pubsub = cache.pubsub()
            try:
                await pubsub.subscribe(self._pubsub_channel(channel_id))
                async for message in pubsub.listen():
                    if message.get("type") != "message":
                        continue
                    raw = message.get("data")
                    if not raw:
                        continue
                    try:
                        env = json.loads(raw)
                    except Exception:
                        continue
                    if env.get("node") == _NODE_ID:
                        continue
                    inner = env.get("payload")
                    if isinstance(inner, dict):
                        await self._send_local(
                            channel_id,
                            json.dumps(inner, ensure_ascii=False, default=str),
                            exclude_client_id=env.get("exclude"),
                        )
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                logger.debug(
                    "Workspace WS Redis listener exited for channel={} ({}: {}).",
                    channel_id,
                    type(exc).__name__,
                    exc,
                )
            finally:
                try:
                    await pubsub.unsubscribe(self._pubsub_channel(channel_id))
                    await pubsub.close()
                except Exception:
                    pass

        self._pubsub_tasks[channel_id] = asyncio.create_task(_listener())

    # ------------------------------------------------------------------
    # Serialized Per-Stream AI Run Queue (1 Active AI Run per Channel/Thread)
    # ------------------------------------------------------------------

    def enqueue_stream_job(
        self,
        stream_id: UUID,
        job_coro_factory: Callable[[], Awaitable[Any]],
    ) -> int:
        """Enqueue an async AI run for `stream_id` and return its 1-based queue position."""
        queue = self._stream_queues.setdefault(stream_id, _SerializedStreamQueue())
        queue.pending.append(job_coro_factory)
        position = len(queue.pending) + (1 if queue.active else 0)

        if queue.worker_task is None or queue.worker_task.done():
            queue.worker_task = asyncio.create_task(self._drain_stream_queue(stream_id))
        return position

    async def _drain_stream_queue(self, stream_id: UUID) -> None:
        queue = self._stream_queues.get(stream_id)
        if queue is None:
            return
        try:
            while queue.pending:
                factory = queue.pending.popleft()
                queue.active = True
                try:
                    await factory()
                except Exception as exc:
                    logger.exception(
                        "Serialized Workspace AI job failed for stream={}: {}",
                        stream_id,
                        exc,
                    )
                finally:
                    queue.active = False
        finally:
            if not queue.pending:
                self._stream_queues.pop(stream_id, None)

    def _evict_expired_runs(self) -> None:
        now = time.monotonic()
        expired = [
            rid
            for rid, entry in self._run_entries.items()
            if entry.handle.finished
            and entry.handle.finished_at is not None
            and (now - entry.handle.finished_at) > _COMPLETED_RUN_RETENTION_SEC
        ]
        for rid in expired:
            self._run_entries.pop(rid, None)

    def create_run_stream(
        self,
        *,
        run_id: UUID,
        workspace_id: UUID,
        channel_id: UUID,
        thread_id: UUID | None,
        owner_user_id: UUID,
    ) -> RunHandle:
        """Register or return a re-attachable SSE RunHandle for a workspace AI run."""
        self._evict_expired_runs()
        existing = self._run_entries.get(run_id)
        if existing is not None:
            return existing.handle
        handle = RunHandle(
            run_id=run_id,
            owner_user_id=owner_user_id,
            conversation_id=thread_id or channel_id,
        )
        self._run_entries[run_id] = _WorkspaceRunEntry(
            workspace_id=workspace_id,
            channel_id=channel_id,
            thread_id=thread_id,
            handle=handle,
        )
        return handle

    def get_run_stream(
        self,
        *,
        run_id: UUID,
        workspace_id: UUID,
        channel_id: UUID,
    ) -> RunHandle | None:
        """Look up a workspace AI run's SSE handle (accessible to any channel member)."""
        self._evict_expired_runs()
        entry = self._run_entries.get(run_id)
        if entry is None:
            return None
        if entry.workspace_id != workspace_id or entry.channel_id != channel_id:
            return None
        return entry.handle

    def bind_run_task(self, run_id: UUID, task: asyncio.Task[Any] | None) -> None:
        entry = self._run_entries.get(run_id)
        if entry is not None:
            entry.active_task = task

    def is_run_cancelled(self, run_id: UUID) -> bool:
        entry = self._run_entries.get(run_id)
        return bool(entry and entry.cancelled)

    def cancel_run_stream(
        self,
        *,
        run_id: UUID,
        workspace_id: UUID,
        channel_id: UUID,
    ) -> bool:
        """Cancel a queued or running workspace AI run."""
        entry = self._run_entries.get(run_id)
        if entry is None or entry.workspace_id != workspace_id or entry.channel_id != channel_id:
            return False
        entry.cancelled = True
        if entry.active_task is not None and not entry.active_task.done():
            entry.active_task.cancel()
        return True

    def is_stream_busy(self, stream_id: UUID) -> bool:
        queue = self._stream_queues.get(stream_id)
        return bool(queue and (queue.active or queue.pending))

    async def wait_stream_idle(self, stream_id: UUID) -> None:
        """Await completion of queued/active jobs on `stream_id` (primarily for tests & shutdown)."""
        queue = self._stream_queues.get(stream_id)
        if queue is not None and queue.worker_task is not None:
            await queue.worker_task

    async def shutdown(self) -> None:
        """Cancel pubsub listeners and drain active stream workers cleanly on shutdown."""
        for task in list(self._pubsub_tasks.values()):
            if not task.done():
                task.cancel()
        self._pubsub_tasks.clear()
        workers = [
            q.worker_task
            for q in list(self._stream_queues.values())
            if q.worker_task is not None and not q.worker_task.done()
        ]
        if workers:
            await asyncio.gather(*workers, return_exceptions=True)
        self._stream_queues.clear()
        self._rooms.clear()
        self._run_entries.clear()


workspace_realtime_hub = WorkspaceRealtimeHub()


__all__ = [
    "WorkspacePeer",
    "WorkspaceRealtimeHub",
    "authenticate_cowork_websocket",
    "workspace_realtime_hub",
]
