import json
from uuid import UUID
from loguru import logger
from fastapi import Depends
from fastapi.params import Depends as DependsParam
import redis.asyncio as aioredis

from clients.redis_client import redis_client
from core.runtime_config import get_runtime_config
from database.cache_session import get_async_cache
from core.settings import settings

MEMORY_HOT_CACHE_TTL_SEC = 86400  # 24 hours
MEMORY_WRITE_LOCK_TTL_SEC = 30    # 30 seconds
ATTACHMENT_PREVIEW_CACHE_TTL_SEC = 900  # 15 minutes
DOC_MANIFEST_CACHE_TTL_SEC = 3600       # 1 hour

# Atomic compare-and-delete so a worker never releases another worker's lock after TTL expiry.
_RELEASE_LOCK_LUA = """
if redis.call("GET", KEYS[1]) == ARGV[1] then
    return redis.call("DEL", KEYS[1])
else
    return 0
end
"""

class MaintainCacheKeyUtils:
    
    def __init__(self, async_cache: aioredis.Redis = Depends(get_async_cache)):
        # When instantiated directly outside FastAPI DI (e.g., background tasks or
        # PersonalMemoryService), the default evaluates to a Depends marker instead
        # of an actual Redis client. Unwrap it and lazily resolve redis_client().
        self._async_cache: aioredis.Redis | None = (
            None if isinstance(async_cache, DependsParam) else async_cache
        )

    @property
    def async_cache(self) -> aioredis.Redis | None:
        if self._async_cache is not None:
            return self._async_cache
        return redis_client()

    @async_cache.setter
    def async_cache(self, value: aioredis.Redis | None) -> None:
        self._async_cache = None if isinstance(value, DependsParam) else value

    async def profile_completion_cache(self, user_id: str, is_profile_completed: bool):
        """
        Implementation References:
        - dependencies/current_user/require_completed_profile()
        - modules/authentication/auth_service/AuthenticationService
        """
        # Cache dedicated profile completion flag for lightweight dependency checks
        profile_cache_key = self.get_profile_completion_key(user_id)
        try:
            await self.async_cache.set(
                name=profile_cache_key,
                value="1" if is_profile_completed else "0",
                ex=settings.REFRESH_JWT_EXPIRY_SEC
            )
        except Exception as e:
            logger.warning(f"Failed to cache profile completion status in Redis: {e}")

    def get_profile_completion_key(self, user_id: str) -> str:
        return f"user:profile_completed:{user_id}"


    async def record_failed_login(
        self,
        ip: str,
        username: str,
        window_sec: int | None = None,
        max_attempts: int | None = None,
    ) -> bool:
        """
        Record a failed login attempt for (IP, Username) pair in Redis.
        Returns True if threshold reached and lockout key was created.
        """
        ttl_cfg = get_runtime_config().cache_ttls
        window_sec = (
            window_sec if window_sec is not None else ttl_cfg.failed_login_window_sec
        )
        max_attempts = (
            max_attempts
            if max_attempts is not None
            else ttl_cfg.failed_login_max_attempts
        )
        count_key = self.get_failed_login_count_key(ip, username)
        block_key = self.get_failed_login_block_key(ip, username)
        try:
            current_attempts = await self.async_cache.incr(count_key)
            if current_attempts == 1:
                await self.async_cache.expire(count_key, window_sec)

            if current_attempts >= max_attempts:
                await self.async_cache.set(name=block_key, value="1", ex=window_sec)
                return True
            return False
        except Exception as e:
            logger.warning(f"Failed to record failed login attempt in Redis: {e}")
            return False


    async def clear_failed_login(self, ip: str, username: str):
        """Clear failed attempt counter and lockout block keys on successful login."""
        count_key = self.get_failed_login_count_key(ip, username)
        block_key = self.get_failed_login_block_key(ip, username)
        try:
            await self.async_cache.delete(count_key, block_key)
        except Exception as e:
            logger.warning(f"Failed to clear failed login state in Redis: {e}")
            
            
    def get_failed_login_count_key(self, ip: str, username: str) -> str:
        return f"failed_login_count:{ip}:{username}"

    def get_failed_login_block_key(self, ip: str, username: str) -> str:
        return f"failed_login_block:{ip}:{username}"

    def create_cache_key(self, session_id: str, user_id: str) -> str:
        return f"sessions:{session_id}:user:{user_id}"
    
    def create_cache_name(self, user_id: str) -> str:
        return f"user:sessions:{user_id}"

    
    def create_user_permission_cache_key(self, user_id: str) -> str:
        """
        Key Pattern: 'user_permission:{user_id}'
        
        Set Location:
        - modules/rbac/rbac_service.py -> RBACService.get_or_cache_user_permissions()
        
        Read Location:
        - dependencies/rbac_guard.py -> require_permission(), require_role(), require_any_permission()
        
        Invalidate Location:
        - modules/rbac/rbac_service.py -> RBACService.invalidate_user_permissions()
        """
        return f"user_permission:{user_id}"


    async def cache_user_permissions(self, user_id: str, payload: dict):
        """
        Caches user roles and permission codes in Redis.
        Called by RBACService when warming cache on cache miss.
        """
        key = self.create_user_permission_cache_key(user_id)
        try:
            serialized_payload = json.dumps(payload, default=str)
            await self.async_cache.set(
                name=key,
                value=serialized_payload,
                ex=settings.REFRESH_JWT_EXPIRY_SEC
            )
        except Exception as e:
            logger.warning(f"Failed to cache user permissions for user {user_id} in Redis: {e}")


    async def invalidate_user_permission_cache(self, user_id: str):
        """
        Invalidates user permissions cache in Redis.
        Called by Superadmin endpoints when assigning/revoking roles or permissions.
        """
        key = self.create_user_permission_cache_key(user_id)
        try:
            await self.async_cache.delete(key)
            logger.info(f"Invalidated user permission cache in Redis for user {user_id}")
        except Exception as e:
            logger.warning(f"Failed to invalidate user permission cache for user {user_id} in Redis: {e}")


    async def is_ip_user_blocked(self, ip: str, username: str) -> bool:
        """Check if specific (IP, Username) pair is currently locked out in Redis."""
        block_key = self.get_failed_login_block_key(ip, username)
        try:
            return bool(await self.async_cache.exists(block_key))
        except Exception as e:
            logger.warning(f"Failed to check IP/Username lockout status in Redis: {e}")
            return False
        
        
    async def admin_unblock_user(self, username: str):
        # Search for any active IP block keys for this username in Redis
        async for key in self.async_cache.scan_iter(f"failed_login_block:*:{username}"):
            await self.async_cache.delete(key)
        async for key in self.async_cache.scan_iter(f"failed_login_count:*:{username}"):
            await self.async_cache.delete(key)

    # -------------------------------------------------------------------------
    # Conversational Memory (Topic Buckets) Key & State Helpers (Personal & Workspace)
    # -------------------------------------------------------------------------

    @staticmethod
    def get_memory_focus_topic_key(
        conversation_id: str | UUID,
        *,
        scope_prefix: str = "memory",
    ) -> str:
        """Redis key for the conversation/channel's active focus Topic Brief."""
        return f"{scope_prefix}:focus:{conversation_id}"

    @staticmethod
    def get_memory_recent_turns_key(
        conversation_id: str | UUID,
        *,
        scope_prefix: str = "memory",
    ) -> str:
        """Redis key for the conversation/channel's last N active turns."""
        return f"{scope_prefix}:recent:{conversation_id}"

    @staticmethod
    def get_memory_turn_key(
        conversation_id: str | UUID,
        turn_id: str | UUID,
        *,
        scope_prefix: str = "memory",
    ) -> str:
        """Redis key for an individual cached turn (matches MCP TurnMemoryRepository)."""
        if scope_prefix == "memory":
            return f"thread:{conversation_id}:turn:{turn_id}"
        return f"{scope_prefix}:thread:{conversation_id}:turn:{turn_id}"

    @staticmethod
    def get_memory_write_lock_key(
        conversation_id: str | UUID,
        *,
        scope_prefix: str = "memory",
    ) -> str:
        """Redis distributed lock key guarding concurrent background memory writes."""
        return f"{scope_prefix}:lock:{conversation_id}"


    async def acquire_memory_write_lock(
        self,
        conversation_id: str | UUID,
        lock_token: str,
        ttl_sec: int | None = None,
        *,
        scope_prefix: str = "memory",
    ) -> bool:
        """Acquire a short-lived NX EX lock for background summarization."""
        ttl_sec = (
            ttl_sec
            if ttl_sec is not None
            else get_runtime_config().cache_ttls.memory_write_lock_ttl_sec
        )
        key = self.get_memory_write_lock_key(conversation_id, scope_prefix=scope_prefix)
        try:
            acquired = await self.async_cache.set(
                name=key,
                value=lock_token,
                nx=True,
                ex=ttl_sec,
            )
            return bool(acquired)
        except Exception as exc:
            logger.warning(f"Failed to acquire memory write lock for {conversation_id}: {exc}")
            return False


    async def release_memory_write_lock(
        self,
        conversation_id: str | UUID,
        lock_token: str,
        *,
        scope_prefix: str = "memory",
    ) -> bool:
        """Atomically release the memory write lock only if owned by `lock_token`."""
        key = self.get_memory_write_lock_key(conversation_id, scope_prefix=scope_prefix)
        try:
            released = await self.async_cache.eval(_RELEASE_LOCK_LUA, 1, key, lock_token)
            return bool(released)
        except Exception as exc:
            logger.warning(f"Failed to release memory write lock for {conversation_id}: {exc}")
            return False


    async def cache_memory_hot_state(
        self,
        conversation_id: str | UUID,
        focus_topic_payload: dict | None,
        recent_turns_payload: list[dict],
        turn_payload: dict | None = None,
        ttl_sec: int | None = None,
        *,
        scope_prefix: str = "memory",
    ) -> None:
        """Atomically refresh focus topic, recent turns, and latest turn detail with mandatory TTL."""
        ttl_sec = (
            ttl_sec
            if ttl_sec is not None
            else get_runtime_config().cache_ttls.memory_hot_cache_ttl_sec
        )
        focus_key = self.get_memory_focus_topic_key(conversation_id, scope_prefix=scope_prefix)
        recent_key = self.get_memory_recent_turns_key(conversation_id, scope_prefix=scope_prefix)
        try:
            async with self.async_cache.pipeline(transaction=True) as pipe:
                if focus_topic_payload is not None:
                    pipe.set(
                        name=focus_key,
                        value=json.dumps(focus_topic_payload, default=str),
                        ex=ttl_sec,
                    )
                pipe.set(
                    name=recent_key,
                    value=json.dumps(recent_turns_payload, default=str),
                    ex=ttl_sec,
                )
                if turn_payload is not None and turn_payload.get("turn_id"):
                    turn_key = self.get_memory_turn_key(
                        conversation_id,
                        turn_payload["turn_id"],
                        scope_prefix=scope_prefix,
                    )
                    pipe.set(
                        name=turn_key,
                        value=json.dumps(turn_payload, default=str),
                        ex=ttl_sec,
                    )
                await pipe.execute()
        except Exception as exc:
            logger.warning(f"Failed to cache memory hot state for {conversation_id}: {exc}")

    async def get_memory_focus_topic(
        self,
        conversation_id: str | UUID,
        *,
        scope_prefix: str = "memory",
    ) -> dict | None:
        """Read cached active focus Topic Brief from Redis; returns None on miss or error."""
        key = self.get_memory_focus_topic_key(conversation_id, scope_prefix=scope_prefix)
        try:
            raw = await self.async_cache.get(key)
            if raw is None:
                return None
            data = json.loads(raw) if isinstance(raw, (str, bytes, bytearray)) else raw
            return data if isinstance(data, dict) else None
        except Exception as exc:
            logger.warning(f"Failed to read memory focus topic for {conversation_id}: {exc}")
            return None

    async def get_memory_recent_turns(
        self,
        conversation_id: str | UUID,
        *,
        scope_prefix: str = "memory",
    ) -> list[dict] | None:
        """Read cached recent active-branch turns from Redis; returns None on miss or error."""
        key = self.get_memory_recent_turns_key(conversation_id, scope_prefix=scope_prefix)
        try:
            raw = await self.async_cache.get(key)
            if raw is None:
                return None
            data = json.loads(raw) if isinstance(raw, (str, bytes, bytearray)) else raw
            if not isinstance(data, list):
                return None
            return [item for item in data if isinstance(item, dict)]
        except Exception as exc:
            logger.warning(f"Failed to read memory recent turns for {conversation_id}: {exc}")
            return None

    async def cache_memory_turn_details(
        self,
        conversation_id: str | UUID,
        turns: list[dict],
        ttl_sec: int | None = None,
        *,
        scope_prefix: str = "memory",
    ) -> None:
        """Batch-cache individual TurnDetail payloads in Redis with mandatory TTL."""
        ttl_sec = (
            ttl_sec
            if ttl_sec is not None
            else get_runtime_config().cache_ttls.memory_hot_cache_ttl_sec
        )
        valid_turns = [t for t in turns if isinstance(t, dict) and t.get("turn_id")]
        if not valid_turns:
            return
        try:
            async with self.async_cache.pipeline(transaction=True) as pipe:
                for turn in valid_turns:
                    turn_key = self.get_memory_turn_key(
                        conversation_id,
                        turn["turn_id"],
                        scope_prefix=scope_prefix,
                    )
                    pipe.set(
                        name=turn_key,
                        value=json.dumps(turn, default=str),
                        ex=ttl_sec,
                    )
                await pipe.execute()
        except Exception as exc:
            logger.warning(f"Failed to batch-cache memory turn details for {conversation_id}: {exc}")


    async def invalidate_conversation_memory_cache(
        self,
        conversation_id: str | UUID,
        include_turns: bool = False,
        *,
        scope_prefix: str = "memory",
    ) -> None:
        """Invalidate hot memory cache keys (e.g. on branch switch or conversation delete)."""
        keys_to_delete = [
            self.get_memory_focus_topic_key(conversation_id, scope_prefix=scope_prefix),
            self.get_memory_recent_turns_key(conversation_id, scope_prefix=scope_prefix),
        ]
        try:
            await self.async_cache.delete(*keys_to_delete)
            if include_turns:
                pattern = (
                    f"thread:{conversation_id}:turn:*"
                    if scope_prefix == "memory"
                    else f"{scope_prefix}:thread:{conversation_id}:turn:*"
                )
                async for key in self.async_cache.scan_iter(pattern):
                    await self.async_cache.delete(key)
        except Exception as exc:
            logger.warning(f"Failed to invalidate memory cache for {conversation_id}: {exc}")

    # =====================================================================
    # Chat Attachment Ephemeral Preview Cache (In-Flight RAG Carryover)
    # =====================================================================

    def get_attachment_preview_key(self, document_id: str | UUID) -> str:
        """Redis key for fast-extracted ephemeral document preview while RAG indexing runs."""
        return f"chat:attach_preview:{document_id}"

    async def get_attachment_preview_cache(
        self,
        document_id: str | UUID,
    ) -> dict | None:
        """Read cached fast-extracted preview payload for an in-flight document, or None."""
        cache = self.async_cache
        if cache is None:
            return None
        key = self.get_attachment_preview_key(document_id)
        try:
            raw = await cache.get(key)
            if raw is None:
                return None
            data = json.loads(raw) if isinstance(raw, (str, bytes, bytearray)) else raw
            return data if isinstance(data, dict) else None
        except Exception as exc:
            logger.warning(f"Failed to read attachment preview cache for {document_id}: {exc}")
            return None

    async def set_attachment_preview_cache(
        self,
        document_id: str | UUID,
        payload: dict,
        ttl_sec: int | None = None,
    ) -> None:
        """Store fast-extracted preview payload in Redis with mandatory TTL."""
        ttl_sec = (
            ttl_sec
            if ttl_sec is not None
            else get_runtime_config().cache_ttls.attachment_preview_cache_ttl_sec
        )
        cache = self.async_cache
        if cache is None:
            return
        key = self.get_attachment_preview_key(document_id)
        try:
            await cache.set(
                name=key,
                value=json.dumps(payload, default=str),
                ex=ttl_sec,
            )
        except Exception as exc:
            logger.warning(f"Failed to cache attachment preview for {document_id}: {exc}")

    async def invalidate_attachment_preview_cache(
        self,
        document_id: str | UUID,
    ) -> None:
        """Delete ephemeral preview cache once background RAG ingestion finishes or fails."""
        cache = self.async_cache
        if cache is None:
            return
        key = self.get_attachment_preview_key(document_id)
        try:
            await cache.delete(key)
        except Exception as exc:
            logger.warning(f"Failed to invalidate attachment preview cache for {document_id}: {exc}")

    # =====================================================================
    # Source Manifest Cache (Manifest-CAG / CRAG)
    # =====================================================================

    def get_document_manifest_key(self, document_id: str | UUID) -> str:
        """Redis key for compact document outline & table manifest."""
        return f"doc:manifest:{document_id}"

    async def get_document_manifest_cache(
        self,
        document_id: str | UUID,
    ) -> dict | None:
        """Read cached compact manifest for ``document_id``, or None."""
        cache = self.async_cache
        if cache is None:
            return None
        key = self.get_document_manifest_key(document_id)
        try:
            raw = await cache.get(key)
            if raw is None:
                return None
            data = json.loads(raw) if isinstance(raw, (str, bytes, bytearray)) else raw
            return data if isinstance(data, dict) else None
        except Exception as exc:
            logger.warning(f"Failed to read document manifest cache for {document_id}: {exc}")
            return None

    async def set_document_manifest_cache(
        self,
        document_id: str | UUID,
        payload: dict,
        ttl_sec: int | None = None,
    ) -> None:
        """Cache compact document manifest with mandatory TTL."""
        ttl_sec = (
            ttl_sec
            if ttl_sec is not None
            else get_runtime_config().cache_ttls.doc_manifest_cache_ttl_sec
        )
        cache = self.async_cache
        if cache is None:
            return
        key = self.get_document_manifest_key(document_id)
        try:
            await cache.set(
                name=key,
                value=json.dumps(payload, default=str),
                ex=ttl_sec,
            )
        except Exception as exc:
            logger.warning(f"Failed to cache document manifest for {document_id}: {exc}")

    async def invalidate_document_manifest_cache(
        self,
        document_id: str | UUID,
    ) -> None:
        """Invalidate cached manifest after ingestion/re-ingestion."""
        cache = self.async_cache
        if cache is None:
            return
        key = self.get_document_manifest_key(document_id)
        try:
            await cache.delete(key)
        except Exception as exc:
            logger.warning(f"Failed to invalidate document manifest cache for {document_id}: {exc}")
