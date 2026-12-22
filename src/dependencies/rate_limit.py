from core.runtime_config import get_runtime_config
from core.settings import settings
from database.cache_session import get_async_cache
from fastapi import Depends, Request
import redis.asyncio as aioredis
from loguru import logger

from exceptions.app_exception import TooManyRequestsException, UnauthorizedException


def rate_limit_by_ip(
    max_requests: int | None = None,
    window_sec: int | None = None,
    verify_secret_header: bool = True,
):
    """Rate limit dependency that restricts client requests by IP address using Redis."""

    async def dependency(
        request: Request,
        redis: aioredis.Redis = Depends(get_async_cache)
    ):
        rl_cfg = get_runtime_config().rate_limits
        base_max = max_requests if max_requests is not None else rl_cfg.default_ip_max_requests
        effective_max = max(1, int(round(base_max * rl_cfg.global_multiplier)))
        effective_window = (
            window_sec if window_sec is not None else rl_cfg.default_ip_window_sec
        )
        if verify_secret_header:
            # check client's secret header value against server secret header for security
            secret_header = request.headers.get(settings.SECRET_HEADER_NAME, "xxx")

            if secret_header != settings.SECRET_HEADER_VALUE:
                logger.warning("Unidentified client trying to access resource.")
                raise UnauthorizedException(
                    message="Unauthorized requests not allowed.",
                    error_code="UNAUTHORIZED"
                )
        
        # Secure client IP resolution behind proxies (X-Forwarded-For)
        x_forwarded_for = request.headers.get("X-Forwarded-For")
        if x_forwarded_for:
            # First IP in the list is the original client IP
            ip = x_forwarded_for.split(",")[0].strip()
        else:
            ip = request.client.host if request.client else "unknown"

        # Unique key per request path and IP
        route = request.scope.get("route")
        endpoint = route.path if route else request.url.path
        key = f"rate_limit:{endpoint}:{ip}"

        try:
            # Atomic increment request count
            current_requests = await redis.incr(key)

            # Set TTL on the first request in the window
            if current_requests == 1:
                await redis.expire(key, effective_window)

            # If request limit is exceeded, raise TooManyRequestsException
            if current_requests > effective_max:
                ttl = await redis.ttl(key)
                retry_after = ttl if ttl > 0 else effective_window
                raise TooManyRequestsException(
                    message="Too many requests. Please try again later.",
                    error_code="RATE_LIMIT_EXCEEDED",
                    details={"retryAfterSeconds": retry_after}
                )
        except TooManyRequestsException:
            raise
        except Exception as e:
            # Fallback gracefully if Redis is down or experiences connection drops
            logger.warning(f"Rate limiting checks bypassed due to Redis connection issue: {e}")

    return dependency


def rate_limit_by_user(
    max_requests: int | None = None,
    window_sec: int | None = None,
):
    """Rate limit dependency that restricts authenticated requests by user_id using Redis."""

    async def dependency(
        request: Request,
        redis: aioredis.Redis = Depends(get_async_cache)
    ):
        rl_cfg = get_runtime_config().rate_limits
        base_max = max_requests if max_requests is not None else rl_cfg.default_user_max_requests
        effective_max = max(1, int(round(base_max * rl_cfg.global_multiplier)))
        effective_window = (
            window_sec if window_sec is not None else rl_cfg.default_user_window_sec
        )
        user_id = getattr(request.state, "user_id", None)
        if not user_id:
            x_forwarded_for = request.headers.get("X-Forwarded-For")
            if x_forwarded_for:
                identifier = x_forwarded_for.split(",")[0].strip()
            else:
                identifier = request.client.host if request.client else "unknown"
            key_suffix = f"ip:{identifier}"
        else:
            key_suffix = f"user:{user_id}"

        route = request.scope.get("route")
        endpoint = route.path if route else request.url.path
        key = f"rate_limit:{endpoint}:{key_suffix}"

        try:
            current_requests = await redis.incr(key)

            if current_requests == 1:
                await redis.expire(key, effective_window)

            if current_requests > effective_max:
                ttl = await redis.ttl(key)
                retry_after = ttl if ttl > 0 else effective_window
                raise TooManyRequestsException(
                    message="Too many requests. Please try again later.",
                    error_code="RATE_LIMIT_EXCEEDED",
                    details={"retryAfterSeconds": retry_after}
                )
        except TooManyRequestsException:
            raise
        except Exception as e:
            logger.warning(f"Rate limiting checks bypassed due to Redis connection issue: {e}")

    return dependency

