from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from typing import Any, Iterator
from uuid import uuid4

from loguru import logger

from core.runtime_config.sections import (
    ConfigSource,
    RuntimeConfigBundle,
    build_runtime_bundle,
)
from core.settings import Settings, settings

CONFIG_INVALIDATION_CHANNEL = "system:config:invalidated"
CONFIG_CACHE_KEY = "system:config:snapshot"
CONFIG_CACHE_TTL_SEC = 86400

# Type aliases for decoupled DB loader callbacks (injected from lifespan/service so core never imports modules)
ConfigEntriesLoader = Callable[[], Awaitable[tuple[int, dict[str, dict[str, Any]]]]]
ConfigVersionLoader = Callable[[], Awaitable[int]]


@dataclass(frozen=True)
class RuntimeConfigSnapshot:
    """Immutable point-in-time snapshot of all Tier 1 runtime configuration sections."""

    version: int
    loaded_at: datetime
    hydrated: bool
    bundle: RuntimeConfigBundle
    raw_overrides: dict[str, dict[str, Any]]
    provenance: dict[str, dict[str, ConfigSource]]

    @property
    def etag(self) -> str:
        return f'W/"cfg-{self.version}"'


_pinned_snapshot_var: ContextVar[RuntimeConfigSnapshot | None] = ContextVar(
    "pinned_runtime_config_snapshot",
    default=None,
)


class RuntimeConfigStore:
    """Process-local RAM store for Tier 1 runtime configuration with Redis Pub/Sub + safety-net polling.

    - Hot-path reads are pure in-memory reference reads (zero DB/Redis I/O).
    - Writes atomically swap the immutable ``RuntimeConfigSnapshot`` reference.
    - Supports single-flight DB reloads, cross-worker Redis Pub/Sub invalidation,
      and 30s ``MAX(version)`` polling fallback when ``ENABLE_REDIS=False`` or Pub/Sub drops.
    """

    def __init__(self, *, env_settings: Settings | None = None) -> None:
        self._env_settings = env_settings
        self._node_id: str = str(uuid4())
        self._reload_lock = asyncio.Lock()
        self._entries_loader: ConfigEntriesLoader | None = None
        self._version_loader: ConfigVersionLoader | None = None
        self._redis_client_getter: Callable[[], Any | None] | None = None
        self._pubsub_task: asyncio.Task[None] | None = None
        self._poll_task: asyncio.Task[None] | None = None
        self._stop_event: asyncio.Event | None = None
        self._snapshot: RuntimeConfigSnapshot = self._build_initial_snapshot()

    def _bridged_env_signature(self) -> tuple[Any, ...]:
        env = self._env_settings if self._env_settings is not None else settings
        return (
            env.MAIN_LLM_MODEL_NAME,
            env.ROUTER_LLM_MODEL_NAME,
            env.RERANKER_MODEL_MODEL_NAME,
            env.LLM_IMAGE_DELIVERY,
            env.LLM_REASONING_EFFORT,
            env.RERANKER_ENABLED,
            env.ENABLE_WEB_SEARCH,
        )

    def _build_initial_snapshot(self) -> RuntimeConfigSnapshot:
        bundle, provenance = build_runtime_bundle(
            db_overrides=None,
            env_settings=self._env_settings,
        )
        self._last_env_sig = self._bridged_env_signature()
        return RuntimeConfigSnapshot(
            version=0,
            loaded_at=datetime.now(timezone.utc),
            hydrated=False,
            bundle=bundle,
            raw_overrides={},
            provenance=provenance,
        )

    @property
    def node_id(self) -> str:
        return self._node_id

    @property
    def is_hydrated(self) -> bool:
        return self._snapshot.hydrated

    @property
    def version(self) -> int:
        return self._snapshot.version

    def get_snapshot(self) -> RuntimeConfigSnapshot:
        """Return the pinned request snapshot when active, else the latest global RAM snapshot."""
        pinned = _pinned_snapshot_var.get()
        if pinned is not None:
            return pinned
        if not self._snapshot.hydrated and not self._snapshot.raw_overrides:
            current_sig = self._bridged_env_signature()
            if current_sig != getattr(self, "_last_env_sig", None):
                self._snapshot = self._build_initial_snapshot()
        return self._snapshot

    def get_global_snapshot(self) -> RuntimeConfigSnapshot:
        """Return the latest global RAM snapshot regardless of request pinning."""
        return self._snapshot

    def get_config(self) -> RuntimeConfigBundle:
        """Return the active frozen ``RuntimeConfigBundle`` (respecting request pinning)."""
        return self.get_snapshot().bundle

    def reset_to_defaults(self, *, env_settings: Settings | None = None) -> RuntimeConfigSnapshot:
        """Reset RAM snapshot back to Tier 0 bridged env + Tier -1 code defaults (useful in tests)."""
        if env_settings is not None:
            self._env_settings = env_settings
        self._snapshot = self._build_initial_snapshot()
        return self._snapshot

    def apply_overrides(
        self,
        *,
        version: int,
        overrides: dict[str, dict[str, Any]],
        hydrated: bool = True,
        env_settings: Settings | None = None,
    ) -> RuntimeConfigSnapshot:
        """Validate and atomically swap the in-process RAM snapshot."""
        bundle, provenance = build_runtime_bundle(
            db_overrides=overrides,
            env_settings=env_settings or self._env_settings,
        )
        new_snapshot = RuntimeConfigSnapshot(
            version=int(version),
            loaded_at=datetime.now(timezone.utc),
            hydrated=hydrated,
            bundle=bundle,
            raw_overrides={k: dict(v) for k, v in overrides.items()},
            provenance=provenance,
        )
        self._snapshot = new_snapshot
        return new_snapshot

    def configure_loaders(
        self,
        *,
        entries_loader: ConfigEntriesLoader,
        version_loader: ConfigVersionLoader,
        redis_client_getter: Callable[[], Any | None] | None = None,
    ) -> None:
        """Register async DB callbacks (and optional Redis getter) used by hydration, cache sync, Pub/Sub, and polling."""
        self._entries_loader = entries_loader
        self._version_loader = version_loader
        if redis_client_getter is not None:
            self._redis_client_getter = redis_client_getter

    def _resolve_redis_client(self, redis_client_obj: Any | None = None) -> Any | None:
        if redis_client_obj is not None:
            return redis_client_obj
        if not settings.ENABLE_REDIS or self._redis_client_getter is None:
            return None
        try:
            return self._redis_client_getter()
        except Exception:
            return None

    async def sync_redis_cache(
        self,
        *,
        version: int,
        overrides: dict[str, dict[str, Any]],
        redis_client_obj: Any | None = None,
    ) -> bool:
        """Persist the latest effective Tier 1 overrides snapshot in Redis alongside PostgreSQL."""
        client = self._resolve_redis_client(redis_client_obj)
        if client is None:
            return False
        payload = json.dumps(
            {
                "version": int(version),
                "overrides": overrides,
            }
        )
        try:
            await client.set(CONFIG_CACHE_KEY, payload, ex=CONFIG_CACHE_TTL_SEC)
            return True
        except Exception as exc:
            logger.warning(
                "Failed to write runtime config snapshot to Redis cache ({}: {}).",
                type(exc).__name__,
                exc,
            )
            return False

    async def load_from_redis_cache(
        self,
        *,
        redis_client_obj: Any | None = None,
    ) -> tuple[int, dict[str, dict[str, Any]]] | None:
        """Read the cached Tier 1 overrides snapshot from Redis when available."""
        client = self._resolve_redis_client(redis_client_obj)
        if client is None:
            return None
        try:
            raw = await client.get(CONFIG_CACHE_KEY)
            if not raw:
                return None
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")
            if not isinstance(raw, str):
                return None
            data = json.loads(raw)
            if not isinstance(data, dict):
                return None
            version = data.get("version")
            overrides = data.get("overrides")
            if not isinstance(version, int) or not isinstance(overrides, dict):
                return None
            return version, {
                str(k): dict(v)
                for k, v in overrides.items()
                if isinstance(v, dict)
            }
        except Exception as exc:
            logger.warning(
                "Failed to read runtime config snapshot from Redis cache ({}: {}); falling back to PostgreSQL.",
                type(exc).__name__,
                exc,
            )
            return None

    async def reload(self, *, force: bool = False) -> RuntimeConfigSnapshot:
        """Single-flight reload backed by PostgreSQL (source of truth) and Redis snapshot cache."""
        if self._entries_loader is None:
            return self._snapshot

        async with self._reload_lock:
            db_version: int | None = None
            if not force and self._version_loader is not None and self._snapshot.hydrated:
                try:
                    db_version = await self._version_loader()
                except Exception as exc:
                    logger.warning(
                        "RuntimeConfigStore version check failed ({}: {}); keeping snapshot v{}.",
                        type(exc).__name__,
                        exc,
                        self._snapshot.version,
                    )
                    return self._snapshot
                if db_version == self._snapshot.version:
                    return self._snapshot

                cached = await self.load_from_redis_cache()
                if cached is not None and cached[0] == db_version:
                    snapshot = self.apply_overrides(
                        version=cached[0],
                        overrides=cached[1],
                        hydrated=True,
                    )
                    logger.info(
                        "RuntimeConfigStore reloaded snapshot from Redis cache (version={}, sections={}).",
                        snapshot.version,
                        len(snapshot.raw_overrides),
                    )
                    return snapshot

            version, overrides = await self._entries_loader()
            snapshot = self.apply_overrides(
                version=version,
                overrides=overrides,
                hydrated=True,
            )
            await self.sync_redis_cache(version=version, overrides=overrides)
            logger.info(
                "RuntimeConfigStore hydrated/reloaded snapshot from PostgreSQL (version={}, sections={}).",
                snapshot.version,
                len(snapshot.raw_overrides),
            )
            return snapshot

    async def publish_invalidation(
        self,
        *,
        version: int,
        section: str,
        redis_client_obj: Any | None = None,
    ) -> bool:
        """Broadcast a lightweight invalidation event over Redis Pub/Sub after DB commit."""
        if redis_client_obj is None:
            return False
        payload = json.dumps(
            {
                "version": int(version),
                "node_id": self._node_id,
                "section": section,
            }
        )
        try:
            await redis_client_obj.publish(CONFIG_INVALIDATION_CHANNEL, payload)
            return True
        except Exception as exc:
            logger.warning(
                "Failed to publish config invalidation event on Redis ({}: {}); "
                "sibling workers will converge via safety-net poll.",
                type(exc).__name__,
                exc,
            )
            return False

    async def start_background_sync(
        self,
        *,
        redis_client_getter: Callable[[], Any | None] | None = None,
        poll_interval_sec: int | None = None,
    ) -> None:
        """Start Redis Pub/Sub listener (when Redis enabled) + 30s safety-net version poll."""
        await self.stop_background_sync()
        self._stop_event = asyncio.Event()

        interval = max(
            5,
            int(
                poll_interval_sec
                if poll_interval_sec is not None
                else settings.SYSTEM_CONFIG_POLL_INTERVAL_SEC
            ),
        )
        if self._version_loader is not None and self._entries_loader is not None:
            self._poll_task = asyncio.create_task(
                self._poll_loop(interval_sec=interval),
                name="runtime-config-version-poll",
            )

        if (
            settings.ENABLE_REDIS
            and redis_client_getter is not None
            and self._entries_loader is not None
        ):
            self._pubsub_task = asyncio.create_task(
                self._pubsub_loop(redis_client_getter),
                name="runtime-config-redis-pubsub",
            )

    async def stop_background_sync(self) -> None:
        """Gracefully cancel and await background sync tasks."""
        if self._stop_event is not None:
            self._stop_event.set()

        tasks = [t for t in (self._pubsub_task, self._poll_task) if t is not None]
        self._pubsub_task = None
        self._poll_task = None
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _poll_loop(self, *, interval_sec: int) -> None:
        assert self._stop_event is not None
        while not self._stop_event.is_set():
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=interval_sec)
                break
            except asyncio.TimeoutError:
                pass
            except asyncio.CancelledError:
                break

            try:
                await self.reload(force=False)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning(
                    "RuntimeConfigStore safety-net poll failed ({}: {}).",
                    type(exc).__name__,
                    exc,
                )

    async def _pubsub_loop(self, redis_client_getter: Callable[[], Any | None]) -> None:
        assert self._stop_event is not None
        backoff = 1.0
        while not self._stop_event.is_set():
            client = redis_client_getter()
            if client is None:
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=5.0)
                    break
                except asyncio.TimeoutError:
                    continue
                except asyncio.CancelledError:
                    break

            pubsub = client.pubsub()
            try:
                await pubsub.subscribe(CONFIG_INVALIDATION_CHANNEL)
                backoff = 1.0
                logger.info(
                    "RuntimeConfigStore subscribed to Redis channel '{}' (node_id={}).",
                    CONFIG_INVALIDATION_CHANNEL,
                    self._node_id,
                )
                while not self._stop_event.is_set():
                    message = await pubsub.get_message(
                        ignore_subscribe_messages=True,
                        timeout=1.0,
                    )
                    if message is None:
                        continue
                    raw_data = message.get("data")
                    if not isinstance(raw_data, str):
                        continue
                    try:
                        event = json.loads(raw_data)
                    except json.JSONDecodeError:
                        continue

                    if event.get("node_id") == self._node_id:
                        continue
                    incoming_version = int(event.get("version", 0))
                    if incoming_version > self._snapshot.version:
                        cached = await self.load_from_redis_cache(redis_client_obj=client)
                        if cached is not None and cached[0] >= incoming_version:
                            self.apply_overrides(
                                version=cached[0],
                                overrides=cached[1],
                                hydrated=True,
                            )
                            logger.info(
                                "RuntimeConfigStore synced snapshot from Redis cache via Pub/Sub (version={}).",
                                cached[0],
                            )
                        else:
                            await self.reload(force=True)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning(
                    "RuntimeConfigStore Redis Pub/Sub loop error ({}: {}); reconnecting in {:.1f}s.",
                    type(exc).__name__,
                    exc,
                    backoff,
                )
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=backoff)
                    break
                except asyncio.TimeoutError:
                    backoff = min(backoff * 2.0, 30.0)
                except asyncio.CancelledError:
                    break
            finally:
                try:
                    await pubsub.unsubscribe(CONFIG_INVALIDATION_CHANNEL)
                    await pubsub.aclose()
                except Exception:
                    pass


runtime_config_store = RuntimeConfigStore()


def get_runtime_config() -> RuntimeConfigBundle:
    """Return the active immutable ``RuntimeConfigBundle`` (request-pinned when inside a request)."""
    return runtime_config_store.get_config()


def get_runtime_config_snapshot() -> RuntimeConfigSnapshot:
    """Return the active ``RuntimeConfigSnapshot`` (including version, etag, and provenance)."""
    return runtime_config_store.get_snapshot()


@contextmanager
def pin_runtime_config(
    snapshot: RuntimeConfigSnapshot | None = None,
) -> Iterator[RuntimeConfigSnapshot]:
    """Pin a single immutable snapshot for the duration of a request or LangGraph run."""
    target = snapshot if snapshot is not None else runtime_config_store.get_global_snapshot()
    token = _pinned_snapshot_var.set(target)
    try:
        yield target
    finally:
        _pinned_snapshot_var.reset(token)
