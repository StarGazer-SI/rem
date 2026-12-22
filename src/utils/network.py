import ipaddress
from urllib.parse import urlparse

_PRIVATE_DNS_SUFFIXES: tuple[str, ...] = (
    ".localhost",
    ".local",
    ".localdomain",
    ".internal",
    ".lan",
    ".home",
    ".arpa",
    ".corp",
    ".intranet",
    ".svc",
    ".cluster.local",
)

_BASE64_REQUIRED_PROVIDER_HOSTS: tuple[str, ...] = (
    "generativelanguage.googleapis.com",
    "aiplatform.googleapis.com",
    "api.anthropic.com",
)


def is_private_or_local_url(endpoint_url: str | None) -> bool:
    """Return True when ``endpoint_url`` targets loopback, private/RFC1918 IPs,
    single-label container hostnames, or internal DNS suffixes.

    ``None`` or blank returns False (e.g., native public AWS S3).
    """
    cleaned = (endpoint_url or "").strip()
    if not cleaned:
        return False

    parsed = urlparse(cleaned if "://" in cleaned else f"http://{cleaned}")
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        return True

    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            return not ip.ipv4_mapped.is_global
        return not ip.is_global

    if "." not in host:
        return True

    return any(host.endswith(suffix) for suffix in _PRIVATE_DNS_SUFFIXES)


def requires_base64_image_delivery(provider_url: str | None) -> bool:
    """Return True for LLM endpoints whose OpenAI-compatible API requires inline data URIs."""
    cleaned = (provider_url or "").strip()
    if not cleaned:
        return False
    parsed = urlparse(cleaned if "://" in cleaned else f"https://{cleaned}")
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    return any(
        host == h or host.endswith(f".{h}") for h in _BASE64_REQUIRED_PROVIDER_HOSTS
    )
