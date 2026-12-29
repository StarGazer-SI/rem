import time
import uuid

from loguru import logger
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send


class LoggingMiddleware:
    """Pure ASGI middleware that traces HTTP requests without buffering SSE streams.

    Using raw ASGI (instead of Starlette's ``BaseHTTPMiddleware``) avoids wrapping
    ``StreamingResponse`` bodies in memory-object pipes, preserving true token-by-token
    TTFT delivery for Server-Sent Events.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        request_id = headers.get("X-Request-ID") or str(uuid.uuid4())
        method = scope.get("method", "GET")
        path = scope.get("path", "/")
        client = scope.get("client")
        client_ip = client[0] if client else "unknown"
        start_time = time.perf_counter()
        status_code = 500

        async def send_with_request_id(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message.get("status", 200))
                mutable_headers = MutableHeaders(scope=message)
                mutable_headers["X-Request-ID"] = request_id
            await send(message)

        with logger.contextualize(request_id=request_id):
            logger.info(
                f"Request started | Method: {method} | Path: {path} | Client IP: {client_ip}"
            )
            try:
                await self.app(scope, receive, send_with_request_id)
            except Exception as exc:
                elapsed = (time.perf_counter() - start_time) * 1000
                logger.error(
                    f"Request crashed | Method: {method} | Path: {path} | "
                    f"Duration: {elapsed:.2f}ms | Error: {str(exc)}"
                )
                raise

            elapsed = (time.perf_counter() - start_time) * 1000
            logger.info(
                f"Request completed | Method: {method} | Path: {path} | "
                f"Status: {status_code} | Duration: {elapsed:.2f}ms"
            )
