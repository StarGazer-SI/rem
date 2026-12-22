import asyncio
from dataclasses import dataclass
import ipaddress
import math
import re
import socket
import time
from typing import Any, Literal
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup, Tag
import httpx
from loguru import logger
import pymupdf

from core.runtime_config import get_runtime_config
from core.settings import settings
from exceptions.app_exception import BadRequestException
from modules.mcp_server.crypto import validate_mcp_endpoint_url

WEB_TOOL_NAMES: frozenset[str] = frozenset({"web_search", "scrape_webpage"})

_DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (compatible; RemAI-WebReader/1.0; +https://localhost)"
)
_MAX_REDIRECT_HOPS = 5

_CONNECTIVITY_ERRNOS: frozenset[int] = frozenset(
    {
        101,   # ENETUNREACH (Linux)
        113,   # EHOSTUNREACH (Linux)
        10051, # WSAENETUNREACH (Windows)
        10065, # WSAEHOSTUNREACH (Windows)
        11001, # WSAHOST_NOT_FOUND (Windows)
        11002, # WSATRY_AGAIN (Windows)
    }
)
_CONNECTIVITY_MESSAGE_MARKERS: tuple[str, ...] = (
    "getaddrinfo failed",
    "failed to resolve",
    "name or service not known",
    "temporary failure in name resolution",
    "nodename nor servname",
    "network is unreachable",
    "no route to host",
    "could not resolve host",
    "dns error",
    "connect error",
    "connection refused",
    "connect timeout",
    "failed to establish a new connection",
)
_RATE_LIMIT_MESSAGE_MARKERS: tuple[str, ...] = (
    "ratelimit",
    "rate limit",
    "202 ratelimit",
    "too many requests",
    "429",
)

_STRIP_TAGS: tuple[str, ...] = (
    "script",
    "style",
    "noscript",
    "svg",
    "canvas",
    "iframe",
    "form",
    "nav",
    "footer",
    "aside",
    "button",
    "input",
    "select",
    "textarea",
    "template",
)
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")


class WebOfflineError(Exception):
    """Raised when outbound internet connectivity / DNS resolution is unavailable."""


class WebRateLimitError(Exception):
    """Raised when the search backend temporarily rate-limits requests."""


class WebSSRFBlockedError(Exception):
    """Raised when a URL or redirect target resolves to a private/local/metadata address."""


class WebFetchError(Exception):
    """Raised for non-connectivity single-site fetch failures (404/403/500/unsupported content)."""


@dataclass(slots=True)
class WebSearchHit:
    title: str
    url: str
    snippet: str
    source_domain: str
    published_at: str | None = None


@dataclass(slots=True)
class WebScrapeResult:
    url: str
    final_url: str
    title: str
    content_markdown: str
    content_type: str
    truncated: bool


class WebConnectivityGuard:
    """Process-wide offline circuit breaker for local / air-gapped deployments.

    When outbound internet connectivity fails, web tools are hidden across the
    active run AND across future runs for ``WEB_OFFLINE_COOLDOWN_SEC`` seconds
    (or permanently until restart when ``WEB_OFFLINE_COOLDOWN_SEC <= 0``).
    """

    def __init__(self) -> None:
        self._offline_until: float | None = None
        self._last_reason: str | None = None

    def is_available(self) -> bool:
        if not get_runtime_config().features_toggles.web_search_enabled:
            return False
        if self._offline_until is None:
            return True
        if math.isinf(self._offline_until):
            return False
        if time.monotonic() < self._offline_until:
            return False
        self._offline_until = None
        self._last_reason = None
        return True

    def mark_offline(self, reason: str = "") -> None:
        cooldown = int(get_runtime_config().features_toggles.web_offline_cooldown_sec)
        was_available = self._offline_until is None
        if cooldown <= 0:
            self._offline_until = math.inf
        else:
            self._offline_until = time.monotonic() + float(cooldown)
        self._last_reason = reason or "No internet connectivity"
        if was_available:
            mode_desc = (
                "until server restart" if cooldown <= 0 else f"for {cooldown}s cooldown"
            )
            logger.warning(
                "Web search/scraping entered offline mode ({}): {}.",
                mode_desc,
                self._last_reason,
            )

    @property
    def last_reason(self) -> str | None:
        return self._last_reason

    def reset(self) -> None:
        """Reset offline state (used by unit tests and manual health checks)."""
        self._offline_until = None
        self._last_reason = None


web_connectivity_guard = WebConnectivityGuard()


def is_web_search_available() -> bool:
    """Return True only when native web search/scraping is enabled and not offline."""
    return web_connectivity_guard.is_available()


def _iter_exception_chain(exc: BaseException) -> list[BaseException]:
    seen: set[int] = set()
    out: list[BaseException] = []
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        out.append(cur)
        cur = cur.__cause__ or cur.__context__
    return out


def is_connectivity_error(exc: BaseException) -> bool:
    """Distinguish true no-internet / DNS failures from single-site HTTP errors."""
    for err in _iter_exception_chain(exc):
        if isinstance(
            err,
            (
                WebOfflineError,
                httpx.ConnectError,
                httpx.ConnectTimeout,
                httpx.NetworkError,
                socket.gaierror,
                ConnectionRefusedError,
            ),
        ):
            return True
        if isinstance(err, OSError) and getattr(err, "errno", None) in _CONNECTIVITY_ERRNOS:
            return True
        msg = f"{type(err).__name__}: {err}".lower()
        if any(marker in msg for marker in _CONNECTIVITY_MESSAGE_MARKERS):
            return True
    return False


def is_rate_limit_error(exc: BaseException) -> bool:
    for err in _iter_exception_chain(exc):
        if isinstance(err, WebRateLimitError):
            return True
        msg = f"{type(err).__name__}: {err}".lower()
        if any(marker in msg for marker in _RATE_LIMIT_MESSAGE_MARKERS):
            return True
    return False


def _extract_domain(url: str) -> str:
    try:
        host = (urlparse(url).hostname or "").strip().lower()
        if host.startswith("www."):
            host = host[4:]
        return host
    except Exception:
        return ""


def _is_disallowed_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return bool(
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_reserved
        or ip_obj.is_multicast
        or ip_obj.is_unspecified
    )


async def validate_public_http_url(url: str) -> str:
    """Validate URL syntax + SSRF policy + DNS-resolved IPs (blocks private/loopback/metadata)."""
    try:
        cleaned = validate_mcp_endpoint_url(url, allowed_hosts_raw="")
    except BadRequestException as exc:
        raise WebSSRFBlockedError(exc.message) from exc

    parsed = urlparse(cleaned)
    hostname = (parsed.hostname or "").strip().lower().rstrip(".")
    if not hostname:
        raise WebSSRFBlockedError("URL must include a valid hostname.")

    # Direct IP literal was already checked by validate_mcp_endpoint_url
    try:
        ip_literal = ipaddress.ip_address(hostname)
    except ValueError:
        ip_literal = None

    if ip_literal is not None:
        if _is_disallowed_ip(ip_literal):
            raise WebSSRFBlockedError("Target IP address is blocked by SSRF policy.")
        return cleaned

    loop = asyncio.get_running_loop()
    try:
        infos = await loop.getaddrinfo(
            hostname,
            parsed.port or (443 if parsed.scheme == "https" else 80),
            type=socket.SOCK_STREAM,
        )
    except socket.gaierror as exc:
        raise WebOfflineError(f"DNS lookup failed for '{hostname}': {exc}") from exc
    except OSError as exc:
        raise WebOfflineError(f"Network resolution failed for '{hostname}': {exc}") from exc

    if not infos:
        raise WebOfflineError(f"No DNS records resolved for '{hostname}'.")

    for info in infos:
        sockaddr = info[4]
        if not sockaddr:
            continue
        raw_ip = str(sockaddr[0]).split("%")[0]
        try:
            resolved_ip = ipaddress.ip_address(raw_ip)
        except ValueError:
            continue
        if _is_disallowed_ip(resolved_ip):
            raise WebSSRFBlockedError(
                f"Hostname '{hostname}' resolved to a non-public IP address and was blocked."
            )

    return cleaned


def _ddgs_search_sync(
    *,
    query: str,
    max_results: int,
    topic: Literal["general", "news"],
    time_range: Literal["d", "w", "m", "y"] | None,
    timeout: float,
) -> list[dict[str, Any]]:
    from ddgs import DDGS

    web_cfg = get_runtime_config().features_toggles
    with DDGS(timeout=int(max(1, round(timeout)))) as ddgs:
        if topic == "news":
            rows = ddgs.news(
                query,
                region=web_cfg.web_search_region,
                safesearch=web_cfg.web_search_safesearch,
                timelimit=time_range,
                max_results=max_results,
            )
        else:
            rows = ddgs.text(
                query,
                region=web_cfg.web_search_region,
                safesearch=web_cfg.web_search_safesearch,
                timelimit=time_range,
                max_results=max_results,
            )
    return list(rows or [])


async def search_web_ddgs(
    *,
    query: str,
    max_results: int = 5,
    topic: Literal["general", "news"] = "general",
    time_range: Literal["d", "w", "m", "y"] | None = None,
) -> list[WebSearchHit]:
    """Run zero-key DuckDuckGo search via `ddgs` off the event loop with offline detection."""
    if not is_web_search_available():
        raise WebOfflineError(
            web_connectivity_guard.last_reason or "Web search is currently unavailable."
        )

    cleaned_query = (query or "").strip()
    if not cleaned_query:
        return []

    clamped_max = max(1, min(10, int(max_results)))
    timeout = float(getattr(settings, "WEB_REQUEST_TIMEOUT_SEC", 12.0))

    try:
        raw_rows = await asyncio.wait_for(
            asyncio.to_thread(
                _ddgs_search_sync,
                query=cleaned_query,
                max_results=clamped_max,
                topic=topic,
                time_range=time_range,
                timeout=timeout,
            ),
            timeout=timeout + 3.0,
        )
    except TimeoutError as exc:
        web_connectivity_guard.mark_offline("DuckDuckGo search timed out (no internet)")
        raise WebOfflineError("Web search timed out; no internet connection available.") from exc
    except Exception as exc:
        if is_rate_limit_error(exc):
            raise WebRateLimitError("DuckDuckGo temporarily rate-limited the search request.") from exc
        if is_connectivity_error(exc):
            web_connectivity_guard.mark_offline(f"{type(exc).__name__}: {exc}")
            raise WebOfflineError(str(exc) or "No internet connection available.") from exc
        raise WebFetchError(f"Web search failed ({type(exc).__name__}).") from exc

    hits: list[WebSearchHit] = []
    seen_urls: set[str] = set()
    for row in raw_rows:
        if not isinstance(row, dict):
            continue
        url = str(row.get("href") or row.get("url") or "").strip()
        if not url or not url.startswith(("http://", "https://")):
            continue
        if url in seen_urls:
            continue
        seen_urls.add(url)
        title = str(row.get("title") or url).strip()[:240]
        snippet = str(row.get("body") or row.get("snippet") or "").strip()[:600]
        published = (
            str(row.get("date") or row.get("published") or "").strip() or None
        )
        hits.append(
            WebSearchHit(
                title=title,
                url=url,
                snippet=snippet,
                source_domain=_extract_domain(url),
                published_at=published,
            )
        )
        if len(hits) >= clamped_max:
            break

    return hits


def _html_table_to_markdown(table: Tag) -> str:
    rows: list[list[str]] = []
    for tr in table.find_all("tr"):
        cells = [
            _MULTI_SPACE_RE.sub(" ", cell.get_text(" ", strip=True)).replace("|", "\\|")
            for cell in tr.find_all(["th", "td"])
        ]
        if any(cells):
            rows.append(cells)
    if not rows:
        return ""
    col_count = max(len(r) for r in rows)
    header = rows[0] + [""] * (col_count - len(rows[0]))
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in range(col_count)) + " |",
    ]
    for r in rows[1:40]:
        padded = r + [""] * (col_count - len(r))
        lines.append("| " + " | ".join(padded) + " |")
    return "\n".join(lines)


def _extract_html_to_markdown_sync(html_text: str, *, fallback_title: str) -> tuple[str, str]:
    """Convert raw HTML into clean, compact Markdown without heavy external browser deps."""
    soup = BeautifulSoup(html_text, "lxml")

    title_tag = soup.find("title")
    title = (
        _MULTI_SPACE_RE.sub(" ", title_tag.get_text(" ", strip=True))
        if title_tag
        else fallback_title
    ).strip()[:240] or fallback_title

    for tag in soup.find_all(_STRIP_TAGS):
        tag.decompose()

    # Prefer main article content when substantial
    root: Tag | Any = soup.find("article") or soup.find("main") or soup.body or soup
    if isinstance(root, Tag) and len(root.get_text(" ", strip=True)) < 200 and soup.body is not None:
        root = soup.body

    blocks: list[str] = []
    block_tags = ("h1", "h2", "h3", "h4", "p", "li", "blockquote", "pre", "table")

    for el in root.find_all(block_tags, recursive=True):
        # Avoid double-extracting elements nested inside already-handled tables/pre
        if el.find_parent(["table", "pre"]) is not None and el.name not in ("table", "pre"):
            continue
        name = (el.name or "").lower()
        if name == "table":
            md_tbl = _html_table_to_markdown(el)
            if md_tbl:
                blocks.append(md_tbl)
            continue
        if name == "pre":
            code_txt = el.get_text("\n", strip=True)
            if code_txt:
                blocks.append(f"```\n{code_txt[:3000]}\n```")
            continue

        txt = _MULTI_SPACE_RE.sub(" ", el.get_text(" ", strip=True)).strip()
        if not txt:
            continue
        if name in ("h1", "h2", "h3", "h4"):
            level = int(name[1])
            blocks.append(f"{'#' * level} {txt}")
        elif name == "li":
            blocks.append(f"- {txt}")
        elif name == "blockquote":
            blocks.append(f"> {txt}")
        else:
            blocks.append(txt)

    if not blocks:
        raw_text = root.get_text("\n", strip=True) if root else ""
        cleaned = _MULTI_NEWLINE_RE.sub("\n\n", raw_text).strip()
        return title, cleaned

    # Deduplicate consecutive identical lines
    deduped: list[str] = []
    for blk in blocks:
        if not deduped or deduped[-1] != blk:
            deduped.append(blk)
    markdown = _MULTI_NEWLINE_RE.sub("\n\n", "\n\n".join(deduped)).strip()
    return title, markdown


def _extract_pdf_bytes_sync(raw_bytes: bytes, *, fallback_title: str) -> tuple[str, str]:
    pdf = pymupdf.open(stream=raw_bytes, filetype="pdf")
    try:
        meta_title = (pdf.metadata or {}).get("title") or fallback_title
        title = str(meta_title).strip()[:240] or fallback_title
        pages: list[str] = []
        for idx, page in enumerate(pdf, start=1):
            if idx > 20:
                pages.append("... (remaining PDF pages omitted)")
                break
            txt = (page.get_text("text") or "").strip()
            if txt:
                pages.append(f"## Page {idx}\n\n{txt}")
        return title, "\n\n".join(pages).strip()
    finally:
        pdf.close()


async def scrape_webpage_native(
    *,
    url: str,
    max_chars: int | None = None,
) -> WebScrapeResult:
    """Fetch and extract clean Markdown from a public webpage or PDF with strict SSRF & offline guards."""
    if not is_web_search_available():
        raise WebOfflineError(
            web_connectivity_guard.last_reason or "Web scraping is currently unavailable."
        )

    char_limit = max(
        500,
        min(
            int(getattr(settings, "WEB_SCRAPE_MAX_CHARS", 12_000)),
            int(max_chars or getattr(settings, "WEB_SCRAPE_MAX_CHARS", 12_000)),
        ),
    )
    byte_limit = int(getattr(settings, "WEB_SCRAPE_MAX_BYTES", 2_000_000))
    timeout = float(getattr(settings, "WEB_REQUEST_TIMEOUT_SEC", 12.0))

    current_url = await validate_public_http_url(url)

    try:
        async with httpx.AsyncClient(
            follow_redirects=False,
            timeout=httpx.Timeout(timeout, connect=min(timeout, 6.0)),
            headers={
                "User-Agent": _DEFAULT_USER_AGENT,
                "Accept": "text/html,application/xhtml+xml,application/pdf,text/plain;q=0.9,*/*;q=0.5",
                "Accept-Language": "en-US,en;q=0.9",
            },
        ) as client:
            response: httpx.Response | None = None
            raw_chunks: list[bytes] = []
            total_bytes = 0

            for hop in range(_MAX_REDIRECT_HOPS + 1):
                async with client.stream("GET", current_url) as resp:
                    if resp.status_code in (301, 302, 303, 307, 308):
                        location = resp.headers.get("location")
                        if not location:
                            raise WebFetchError(
                                f"Redirect response ({resp.status_code}) missing Location header."
                            )
                        if hop >= _MAX_REDIRECT_HOPS:
                            raise WebFetchError("Too many HTTP redirects while fetching URL.")
                        next_url = urljoin(current_url, location.strip())
                        current_url = await validate_public_http_url(next_url)
                        continue

                    if resp.status_code >= 400:
                        raise WebFetchError(
                            f"Webpage returned HTTP {resp.status_code}."
                        )

                    response = resp
                    async for chunk in resp.aiter_bytes(chunk_size=16_384):
                        remaining = byte_limit - total_bytes
                        if remaining <= 0:
                            break
                        if len(chunk) > remaining:
                            raw_chunks.append(chunk[:remaining])
                            total_bytes += remaining
                            break
                        raw_chunks.append(chunk)
                        total_bytes += len(chunk)
                    break

            if response is None:
                raise WebFetchError("Failed to retrieve webpage response.")

            content_type = (
                (response.headers.get("content-type") or "text/html")
                .split(";")[0]
                .strip()
                .lower()
            )
            raw_bytes = b"".join(raw_chunks)
    except (WebSSRFBlockedError, WebFetchError, WebOfflineError):
        raise
    except httpx.ReadTimeout as exc:
        # Single-site slow response does NOT mean internet is down
        raise WebFetchError("The target webpage took too long to respond.") from exc
    except Exception as exc:
        if is_connectivity_error(exc):
            web_connectivity_guard.mark_offline(f"{type(exc).__name__}: {exc}")
            raise WebOfflineError(str(exc) or "No internet connection available.") from exc
        raise WebFetchError(f"Failed to fetch webpage ({type(exc).__name__}).") from exc

    fallback_title = _extract_domain(current_url) or current_url
    if content_type == "application/pdf" or current_url.lower().endswith(".pdf"):
        title, content_md = await asyncio.to_thread(
            _extract_pdf_bytes_sync,
            raw_bytes,
            fallback_title=fallback_title,
        )
    elif content_type in ("text/html", "application/xhtml+xml", ""):
        encoding = response.encoding or "utf-8"
        decoded = raw_bytes.decode(encoding, errors="replace")
        title, content_md = await asyncio.to_thread(
            _extract_html_to_markdown_sync,
            decoded,
            fallback_title=fallback_title,
        )
    elif content_type.startswith("text/") or content_type in ("application/json", "application/xml"):
        encoding = response.encoding or "utf-8"
        title = fallback_title
        content_md = raw_bytes.decode(encoding, errors="replace").strip()
    else:
        raise WebFetchError(f"Unsupported webpage content type: '{content_type}'.")

    truncated = len(content_md) > char_limit
    if truncated:
        content_md = content_md[:char_limit].rstrip() + "\n\n... [content truncated]"

    return WebScrapeResult(
        url=url,
        final_url=current_url,
        title=title,
        content_markdown=content_md,
        content_type=content_type or "text/html",
        truncated=truncated,
    )


__all__ = [
    "WEB_TOOL_NAMES",
    "WebConnectivityGuard",
    "WebFetchError",
    "WebOfflineError",
    "WebRateLimitError",
    "WebSSRFBlockedError",
    "WebScrapeResult",
    "WebSearchHit",
    "is_connectivity_error",
    "is_rate_limit_error",
    "is_web_search_available",
    "scrape_webpage_native",
    "search_web_ddgs",
    "validate_public_http_url",
    "web_connectivity_guard",
]
