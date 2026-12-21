import asyncio
import base64
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
import json
import time
from typing import Any
from uuid import UUID, uuid4

from fastapi import WebSocket
import jwt
from loguru import logger

from clients.redis_client import redis_client
from core.settings import settings
from utils.maintain_cache_key import MaintainCacheKeyUtils

_MAX_BUFFERED_YJS_UPDATES = 128
_MAX_WS_BINARY_FRAME_BYTES = 2 * 1024 * 1024  # 2 MB cap per Yjs frame
_LIVE_DRAFT_FLUSH_INTERVAL_SEC = 0.3  # Coalesce rapid keystrokes to Postgres (~3 writes/sec max)
_NODE_ID = uuid4().hex[:12]


@dataclass(slots=True)
class LiveDraftState:
    """Sub-millisecond write-through draft buffer surviving immediate browser hard reloads."""

    document_id: UUID
    owner_user_id: UUID
    content_text: str
    title: str | None = None
    client_id: str | None = None
    client_seq: int | None = None
    base_version: int | None = None
    updated_at_ms: int = 0
    dirty: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_id": str(self.document_id),
            "owner_user_id": str(self.owner_user_id),
            "content_text": self.content_text,
            "title": self.title,
            "client_id": self.client_id,
            "client_seq": self.client_seq,
            "base_version": self.base_version,
            "updated_at_ms": self.updated_at_ms,
            "dirty": self.dirty,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LiveDraftState | None":
        try:
            return cls(
                document_id=UUID(str(data["document_id"])),
                owner_user_id=UUID(str(data["owner_user_id"])),
                content_text=str(data.get("content_text") or ""),
                title=data.get("title"),
                client_id=data.get("client_id"),
                client_seq=(
                    int(data["client_seq"])
                    if data.get("client_seq") is not None
                    else None
                ),
                base_version=(
                    int(data["base_version"])
                    if data.get("base_version") is not None
                    else None
                ),
                updated_at_ms=int(data.get("updated_at_ms") or 0),
                dirty=bool(data.get("dirty", True)),
            )
        except Exception:
            return None


LiveDraftFlushCallback = Callable[[LiveDraftState], Awaitable[Any]]


@dataclass(slots=True)
class CoWorkPeer:
    """Single active WebSocket client connected to a CoWorkspace document room."""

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


async def authenticate_cowork_websocket(websocket: WebSocket) -> UUID | None:
    """Authenticate a CoWorkspace WebSocket using Bearer header, access_token cookie, or `?token=`."""
    if not settings.ENABLE_AUTH_MIDDLEWARE:
        raw_uid = websocket.query_params.get("user_id")
        if raw_uid:
            try:
                return UUID(raw_uid)
            except ValueError:
                return None
        return None

    token: str | None = None
    auth_header = websocket.headers.get("authorization")
    if auth_header and auth_header.startswith("Bearer "):
        token = auth_header.split(" ", 1)[1].strip()
    if not token:
        token = websocket.cookies.get("access_token")
    if not token:
        token = websocket.query_params.get("token")
    if not token:
        return None

    try:
        payload: dict[str, Any] = jwt.decode(
            token,
            key=str(settings.ACCESS_JWT_SECRET_KEY),
            algorithms=[settings.JWT_ALGORITHM],
        )
    except jwt.PyJWTError:
        return None

    if payload.get("type") != "access-token":
        return None

    raw_sub = payload.get("sub")
    raw_sid = payload.get("sid")
    if not raw_sub or not raw_sid:
        return None

    try:
        user_uuid = UUID(str(raw_sub))
    except ValueError:
        return None

    # Validate active session in Redis when Redis is enabled & initialized (matches JWTValidator)
    if settings.ENABLE_REDIS:
        cache = redis_client()
        if cache is not None:
            try:
                cache_key = MaintainCacheKeyUtils().create_cache_key(
                    session_id=str(raw_sid),
                    user_id=str(user_uuid),
                )
                raw_session = await cache.get(cache_key)
                if raw_session is None:
                    return None
                sess = (
                    json.loads(raw_session)
                    if isinstance(raw_session, (str, bytes))
                    else raw_session
                )
                if not isinstance(sess, dict) or not sess.get("is_active"):
                    return None
            except Exception as exc:
                logger.warning(
                    "CoWork WS Redis session check failed ({}: {}).",
                    type(exc).__name__,
                    exc,
                )
                return None

    return user_uuid


class CoWorkRealtimeHub:
    """Environment-agnostic WebSocket collaboration hub for CoWorkspace documents.

    - Supports **binary Yjs CRDT frames** (drop-in compatible with `y-websocket` and
      TipTap `@tiptap/extension-collaboration`) plus **JSON presence/auto-save/AI-edit events**.
    - Runs 100% in-memory locally (`ENABLE_REDIS=False`) and automatically bridges multi-worker
      cloud replicas via Redis Pub/Sub when `ENABLE_REDIS=True` and Redis is initialized.
    - Never requires WebRTC, STUN, or TURN servers; works cleanly behind corporate firewalls.
    """

    def __init__(self) -> None:
        self._rooms: dict[UUID, dict[str, CoWorkPeer]] = {}
        self._yjs_updates: dict[UUID, list[bytes]] = {}
        self._pubsub_tasks: dict[UUID, asyncio.Task[None]] = {}
        self._live_drafts: dict[UUID, LiveDraftState] = {}
        self._flush_tasks: dict[UUID, asyncio.Task[None]] = {}
        self._flush_locks: dict[UUID, asyncio.Lock] = {}

    @staticmethod
    def _channel_name(document_id: UUID) -> str:
        return f"cowork:ws:{document_id}"

    @staticmethod
    def _live_draft_key(document_id: UUID) -> str:
        return f"cowork:live_draft:{document_id}"

    @staticmethod
    def _live_draft_ttl_sec() -> int:
        return max(300, int(getattr(settings, "COWORK_AUTOSAVE_COALESCE_SEC", 600)) + 300)

    def _get_flush_lock(self, document_id: UUID) -> asyncio.Lock:
        lock = self._flush_locks.get(document_id)
        if lock is None:
            lock = asyncio.Lock()
            self._flush_locks[document_id] = lock
        return lock

    async def _default_flush_callback(self, state: LiveDraftState) -> Any:
        """Persist a dirty live draft using an isolated short-lived Postgres session."""
        from clients.postgres_client import postgres_session
        from modules.coworkspace.repository import CoWorkspaceRepository
        from modules.coworkspace.schema import AutoSaveDraftRequest
        from modules.coworkspace.service import CoWorkspaceService

        factory = postgres_session()
        if factory is None:
            return None
        async with factory() as db:
            svc = CoWorkspaceService(repo=CoWorkspaceRepository(db=db))
            return await svc.autosave_draft(
                owner_user_id=state.owner_user_id,
                document_id=state.document_id,
                payload=AutoSaveDraftRequest(
                    content_text=state.content_text,
                    title=state.title,
                    base_version=state.base_version,
                    client_seq=state.client_seq,
                ),
                exclude_ws_client_id=state.client_id,
                from_live_flush=True,
            )

    async def _write_live_draft_redis(self, state: LiveDraftState) -> None:
        if not settings.ENABLE_REDIS:
            return
        cache = redis_client()
        if cache is None:
            return
        try:
            await cache.set(
                self._live_draft_key(state.document_id),
                json.dumps(state.to_dict(), ensure_ascii=False),
                ex=self._live_draft_ttl_sec(),
            )
        except Exception as exc:
            logger.warning(
                "CoWork live draft Redis write failed for doc={} ({}: {}).",
                state.document_id,
                type(exc).__name__,
                exc,
            )

    async def _read_live_draft_redis(self, document_id: UUID) -> LiveDraftState | None:
        if not settings.ENABLE_REDIS:
            return None
        cache = redis_client()
        if cache is None:
            return None
        try:
            raw = await cache.get(self._live_draft_key(document_id))
            if not raw:
                return None
            parsed = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else str(raw))
            if isinstance(parsed, dict):
                return LiveDraftState.from_dict(parsed)
        except Exception as exc:
            logger.warning(
                "CoWork live draft Redis read failed for doc={} ({}: {}).",
                document_id,
                type(exc).__name__,
                exc,
            )
        return None

    async def _delete_live_draft_redis(self, document_id: UUID) -> None:
        if not settings.ENABLE_REDIS:
            return
        cache = redis_client()
        if cache is None:
            return
        try:
            await cache.delete(self._live_draft_key(document_id))
        except Exception:
            pass

    async def record_live_draft(
        self,
        *,
        document_id: UUID,
        owner_user_id: UUID,
        content_text: str,
        title: str | None = None,
        client_id: str | None = None,
        client_seq: int | None = None,
        base_version: int | None = None,
        flush_callback: LiveDraftFlushCallback | None = None,
        schedule_flush: bool = True,
        flush_delay_sec: float = _LIVE_DRAFT_FLUSH_INTERVAL_SEC,
    ) -> tuple[LiveDraftState, bool]:
        """Immediately buffer live edits in RAM + Redis (<1ms) and schedule coalesced DB flush."""
        existing = self._live_drafts.get(document_id)
        if (
            existing is not None
            and client_id is not None
            and existing.client_id == client_id
            and existing.client_seq is not None
            and client_seq is not None
            and client_seq < existing.client_seq
        ):
            return existing, False

        now_ms = max(
            int(time.time() * 1000),
            (existing.updated_at_ms + 1) if existing is not None else 0,
        )
        state = LiveDraftState(
            document_id=document_id,
            owner_user_id=owner_user_id,
            content_text=content_text,
            title=title if title is not None else (existing.title if existing else None),
            client_id=client_id,
            client_seq=client_seq,
            base_version=base_version,
            updated_at_ms=now_ms,
            dirty=True,
        )
        self._live_drafts[document_id] = state
        await self._write_live_draft_redis(state)

        if schedule_flush:
            self._schedule_flush(
                document_id=document_id,
                flush_callback=flush_callback,
                delay_sec=flush_delay_sec,
            )
        return state, True

    def _schedule_flush(
        self,
        *,
        document_id: UUID,
        flush_callback: LiveDraftFlushCallback | None = None,
        delay_sec: float = _LIVE_DRAFT_FLUSH_INTERVAL_SEC,
    ) -> None:
        """Throttle background Postgres flushes (leading timer: flushes at most once per delay_sec)."""
        existing_task = self._flush_tasks.get(document_id)
        if existing_task is not None and not existing_task.done():
            return

        async def _delayed_flush() -> None:
            try:
                if delay_sec > 0:
                    await asyncio.sleep(delay_sec)
                await self.flush_live_draft(
                    document_id,
                    flush_callback=flush_callback,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "Background CoWork live draft flush failed for doc={} ({}: {}).",
                    document_id,
                    type(exc).__name__,
                    exc,
                )
            finally:
                if self._flush_tasks.get(document_id) is asyncio.current_task():
                    self._flush_tasks.pop(document_id, None)

        self._flush_tasks[document_id] = asyncio.create_task(
            _delayed_flush(),
            name=f"cowork-live-flush-{document_id}",
        )

    async def get_live_draft(
        self,
        document_id: UUID,
        *,
        owner_user_id: UUID | None = None,
    ) -> LiveDraftState | None:
        """Return the newest live draft across RAM and Redis (read-your-own-writes)."""
        local = self._live_drafts.get(document_id)
        remote = await self._read_live_draft_redis(document_id)

        chosen: LiveDraftState | None = local
        if remote is not None and (
            chosen is None or remote.updated_at_ms > chosen.updated_at_ms
        ):
            chosen = remote
            self._live_drafts[document_id] = remote

        if chosen is None:
            return None
        if owner_user_id is not None and chosen.owner_user_id != owner_user_id:
            return None
        return chosen

    async def flush_live_draft(
        self,
        document_id: UUID,
        *,
        flush_callback: LiveDraftFlushCallback | None = None,
    ) -> Any | None:
        """Shield-flush the latest dirty live draft to Postgres under a per-document lock."""
        lock = self._get_flush_lock(document_id)
        async with lock:
            pending_task = self._flush_tasks.get(document_id)
            if (
                pending_task is not None
                and pending_task is not asyncio.current_task()
                and not pending_task.done()
            ):
                pending_task.cancel()
                self._flush_tasks.pop(document_id, None)

            state = await self.get_live_draft(document_id)
            if state is None or not state.dirty:
                return None

            snapshot_ms = state.updated_at_ms
            cb = flush_callback or self._default_flush_callback
            result = await asyncio.shield(cb(state))
            if result is None:
                return None

            # Only mark clean if no newer keystrokes arrived while Postgres was committing
            latest = self._live_drafts.get(document_id)
            if latest is None or latest.updated_at_ms <= snapshot_ms:
                if latest is not None:
                    latest.dirty = False
                if self.active_peer_count(document_id) == 0:
                    self._live_drafts.pop(document_id, None)
                await self._delete_live_draft_redis(document_id)
            else:
                self._schedule_flush(
                    document_id=document_id,
                    flush_callback=flush_callback,
                )
            return result

    async def clear_live_draft(
        self,
        document_id: UUID,
        *,
        expected_max_updated_at_ms: int | None = None,
    ) -> None:
        """Invalidate buffered live draft (called on AI edits, rollbacks, deletes, or REST saves)."""
        current = self._live_drafts.get(document_id)
        if (
            expected_max_updated_at_ms is not None
            and current is not None
            and current.updated_at_ms > expected_max_updated_at_ms
        ):
            return

        pending_task = self._flush_tasks.pop(document_id, None)
        if (
            pending_task is not None
            and pending_task is not asyncio.current_task()
            and not pending_task.done()
        ):
            pending_task.cancel()

        self._live_drafts.pop(document_id, None)
        await self._delete_live_draft_redis(document_id)

    def active_peer_count(self, document_id: UUID) -> int:
        return len(self._rooms.get(document_id) or {})

    def list_peers(self, document_id: UUID) -> list[dict[str, Any]]:
        room = self._rooms.get(document_id) or {}
        return [p.to_presence_dict() for p in room.values()]

    async def join(
        self,
        *,
        document_id: UUID,
        websocket: WebSocket,
        user_id: UUID,
        display_name: str | None = None,
    ) -> CoWorkPeer:
        peer = CoWorkPeer(
            websocket=websocket,
            user_id=user_id,
            client_id=uuid4().hex[:12],
            display_name=display_name,
        )
        room = self._rooms.setdefault(document_id, {})
        room[peer.client_id] = peer
        self._ensure_redis_listener(document_id)

        # Send initial presence snapshot + any buffered Yjs CRDT updates to the joining peer
        try:
            await websocket.send_json(
                {
                    "type": "presence_state",
                    "documentId": str(document_id),
                    "selfClientId": peer.client_id,
                    "peers": self.list_peers(document_id),
                }
            )
            for frame in list(self._yjs_updates.get(document_id) or []):
                await websocket.send_bytes(frame)
        except Exception:
            pass

        await self.broadcast_json(
            document_id=document_id,
            payload={
                "type": "peer_joined",
                "documentId": str(document_id),
                "peer": peer.to_presence_dict(),
                "peers": self.list_peers(document_id),
            },
            exclude_client_id=peer.client_id,
        )
        return peer

    async def leave(self, *, document_id: UUID, client_id: str) -> None:
        room = self._rooms.get(document_id)
        if not room:
            return
        peer = room.pop(client_id, None)
        if not room:
            self._rooms.pop(document_id, None)
            self._yjs_updates.pop(document_id, None)
            task = self._pubsub_tasks.pop(document_id, None)
            if task is not None and not task.done():
                task.cancel()
            # Guarantee any dirty real-time draft is flushed to Postgres before releasing room
            try:
                await asyncio.shield(self.flush_live_draft(document_id))
            except Exception as exc:
                logger.warning(
                    "Final CoWork live draft flush on disconnect failed for doc={} ({}: {}).",
                    document_id,
                    type(exc).__name__,
                    exc,
                )
            finally:
                cached = self._live_drafts.get(document_id)
                if cached is None or not cached.dirty:
                    self._live_drafts.pop(document_id, None)
                    self._flush_locks.pop(document_id, None)
            return

        if peer is not None:
            await self.broadcast_json(
                document_id=document_id,
                payload={
                    "type": "peer_left",
                    "documentId": str(document_id),
                    "clientId": client_id,
                    "userId": str(peer.user_id),
                    "peers": self.list_peers(document_id),
                },
            )

    async def broadcast_binary(
        self,
        *,
        document_id: UUID,
        data: bytes,
        exclude_client_id: str | None = None,
        record_history: bool = True,
        publish_redis: bool = True,
    ) -> None:
        if not data or len(data) > _MAX_WS_BINARY_FRAME_BYTES:
            return
        if record_history:
            buf = self._yjs_updates.setdefault(document_id, [])
            buf.append(data)
            if len(buf) > _MAX_BUFFERED_YJS_UPDATES:
                del buf[: len(buf) - _MAX_BUFFERED_YJS_UPDATES]

        await self._send_local_binary(
            document_id=document_id,
            data=data,
            exclude_client_id=exclude_client_id,
        )
        if publish_redis:
            await self._publish_redis(
                document_id=document_id,
                envelope={
                    "origin": _NODE_ID,
                    "kind": "binary",
                    "b64": base64.b64encode(data).decode("ascii"),
                },
            )

    async def broadcast_json(
        self,
        *,
        document_id: UUID,
        payload: dict[str, Any],
        exclude_client_id: str | None = None,
        publish_redis: bool = True,
    ) -> None:
        await self._send_local_json(
            document_id=document_id,
            payload=payload,
            exclude_client_id=exclude_client_id,
        )
        if publish_redis:
            await self._publish_redis(
                document_id=document_id,
                envelope={
                    "origin": _NODE_ID,
                    "kind": "json",
                    "payload": payload,
                },
            )

    async def _send_local_binary(
        self,
        *,
        document_id: UUID,
        data: bytes,
        exclude_client_id: str | None = None,
    ) -> None:
        room = self._rooms.get(document_id)
        if not room:
            return
        dead: list[str] = []
        for cid, peer in list(room.items()):
            if cid == exclude_client_id:
                continue
            try:
                await peer.websocket.send_bytes(data)
            except Exception:
                dead.append(cid)
        for cid in dead:
            room.pop(cid, None)

    async def _send_local_json(
        self,
        *,
        document_id: UUID,
        payload: dict[str, Any],
        exclude_client_id: str | None = None,
    ) -> None:
        room = self._rooms.get(document_id)
        if not room:
            return
        dead: list[str] = []
        for cid, peer in list(room.items()):
            if cid == exclude_client_id:
                continue
            try:
                await peer.websocket.send_json(payload)
            except Exception:
                dead.append(cid)
        for cid in dead:
            room.pop(cid, None)

    async def _publish_redis(
        self,
        *,
        document_id: UUID,
        envelope: dict[str, Any],
    ) -> None:
        if not settings.ENABLE_REDIS:
            return
        cache = redis_client()
        if cache is None:
            return
        try:
            await cache.publish(
                self._channel_name(document_id),
                json.dumps(envelope, ensure_ascii=False),
            )
        except Exception:
            pass

    def _ensure_redis_listener(self, document_id: UUID) -> None:
        if not settings.ENABLE_REDIS or document_id in self._pubsub_tasks:
            return
        cache = redis_client()
        if cache is None or not hasattr(cache, "pubsub"):
            return

        async def _listen() -> None:
            pubsub = cache.pubsub()
            try:
                await pubsub.subscribe(self._channel_name(document_id))
                async for msg in pubsub.listen():
                    if not isinstance(msg, dict) or msg.get("type") != "message":
                        continue
                    raw = msg.get("data")
                    if not raw:
                        continue
                    try:
                        env = json.loads(
                            raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
                        )
                    except Exception:
                        continue
                    if not isinstance(env, dict) or env.get("origin") == _NODE_ID:
                        continue
                    if env.get("kind") == "binary" and env.get("b64"):
                        await self._send_local_binary(
                            document_id=document_id,
                            data=base64.b64decode(env["b64"]),
                        )
                    elif env.get("kind") == "json" and isinstance(env.get("payload"), dict):
                        await self._send_local_json(
                            document_id=document_id,
                            payload=env["payload"],
                        )
            except asyncio.CancelledError:
                raise
            except Exception:
                pass
            finally:
                try:
                    await pubsub.unsubscribe(self._channel_name(document_id))
                    await pubsub.close()
                except Exception:
                    pass

        self._pubsub_tasks[document_id] = asyncio.create_task(
            _listen(),
            name=f"cowork-ws-redis-{document_id}",
        )

    def clear_yjs_buffer(self, document_id: UUID) -> None:
        """Reset buffered Yjs deltas when the server applies an authoritative AI revision."""
        self._yjs_updates.pop(document_id, None)


cowork_realtime_hub = CoWorkRealtimeHub()


__all__ = [
    "CoWorkPeer",
    "CoWorkRealtimeHub",
    "LiveDraftFlushCallback",
    "LiveDraftState",
    "authenticate_cowork_websocket",
    "cowork_realtime_hub",
]
