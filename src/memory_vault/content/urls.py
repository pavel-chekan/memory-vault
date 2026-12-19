"""URL-only detection, policy-free canonicalization and stable URL source IDs.

This module is deliberately dependency-free: it uses only the standard library
(``unicodedata``, ``uuid`` and ``urllib.parse``) and must never import
``httpx``, ``lxml``, the ORM or the web extraction subsystem.

``URL_SOURCE_NAMESPACE`` is a fixed literal UUID used only for URL source IDs.
Changing it changes every derived ``source_id`` and breaks URL dedupe and
source-id stability for already-stored knowledge items, so it must never be
modified.
"""

import unicodedata
import uuid
from typing import Final
from urllib.parse import urlsplit, urlunsplit

URL_SOURCE_NAMESPACE: Final[uuid.UUID] = uuid.UUID("0b8f2b5e-6d4a-4f6c-9a3e-2c7d1e9f5a64")

_ALLOWED_SCHEMES: Final[frozenset[str]] = frozenset({"http", "https"})
_DEFAULT_PORTS: Final[dict[str, int]] = {"http": 80, "https": 443}


def _has_forbidden_characters(text: str) -> bool:
    return any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F or ch == "\\" for ch in text)


def parse_url_only(text: str) -> str | None:
    """Return the canonical URL when ``text`` is URL-only, else ``None``.

    Leading and trailing whitespace is ignored. Trailing sentence punctuation
    is not trimmed, so ``https://example.com.`` is URL-only while
    ``(https://example.com)`` is not.
    """
    candidate = text.strip()
    if not candidate:
        return None

    if _has_forbidden_characters(candidate):
        return None

    try:
        parts = urlsplit(candidate)
    except ValueError:
        return None

    if parts.scheme.lower() not in _ALLOWED_SCHEMES:
        return None

    hostname = parts.hostname
    if hostname is None or not hostname:
        return None

    try:
        _ = parts.port
    except ValueError:
        return None

    try:
        return canonicalize_url(candidate)
    except ValueError:
        return None


def _canonical_host(netloc: str) -> str:
    """Return the canonical host from a URL ``netloc``.

    Lowercases and strips one trailing dot from the host address, rejecting
    hosts that are empty or still end with a dot afterwards. For IPv6 literals
    only the address portion before a ``%`` zone identifier is normalized; the
    zone suffix is preserved verbatim.
    """
    host_port = netloc.rsplit("@", 1)[-1]
    if host_port.startswith("["):
        closing = host_port.find("]")
        if closing == -1:
            raise ValueError("URL host is not well-formed")
        raw_host = host_port[1:closing]
        remainder = host_port[closing + 1 :]
        if remainder and not remainder.startswith(":"):
            raise ValueError("URL host is not well-formed")
    elif ":" in host_port:
        raw_host = host_port.rsplit(":", 1)[0]
    else:
        raw_host = host_port

    if ":" in raw_host:
        address, separator, zone = raw_host.partition("%")
        address = address.lower()
        if address.endswith("."):
            address = address[:-1]
        if not address or address.endswith("."):
            raise ValueError("URL host has invalid trailing dots")
        return f"{address}{separator}{zone}"

    host = raw_host.lower()
    if host.endswith("."):
        host = host[:-1]
    if not host or host.endswith("."):
        raise ValueError("URL host has invalid trailing dots")
    return host


def canonicalize_url(raw: str) -> str:
    """Return the policy-free canonical form of an http(s) URL.

    NFC-normalizes, rejects whitespace, control characters and backslashes,
    lowercases scheme and host, strips one trailing host dot (rejecting hosts
    that are empty or still end with a dot), omits an explicit default port,
    preserves userinfo/path/query, drops the fragment, defaults an empty path
    to ``/`` and keeps Unicode hosts unencoded. IPv6 zone identifiers are kept
    verbatim. Raises ``ValueError`` for anything that is not an http(s) URL
    with a valid host.
    """
    candidate = unicodedata.normalize("NFC", raw).strip()
    if not candidate:
        raise ValueError("URL is empty")

    if _has_forbidden_characters(candidate):
        raise ValueError("URL contains forbidden characters")

    try:
        parts = urlsplit(candidate)
    except ValueError as exc:
        raise ValueError("URL is not well-formed") from exc

    scheme = parts.scheme.lower()
    if scheme not in _ALLOWED_SCHEMES:
        raise ValueError(f"Unsupported URL scheme: {scheme or '(none)'}")

    try:
        hostname = parts.hostname
    except ValueError as exc:
        raise ValueError("URL host is not well-formed") from exc
    if hostname is None or not hostname:
        raise ValueError("URL has no host")

    host = _canonical_host(parts.netloc)

    try:
        port = parts.port
    except ValueError as exc:
        raise ValueError("URL has an invalid port") from exc

    host_header = f"[{host}]" if ":" in host else host

    userinfo = ""
    if "@" in parts.netloc:
        userinfo = parts.netloc.rsplit("@", 1)[0] + "@"

    netloc = f"{userinfo}{host_header}"
    if port is not None and port != _DEFAULT_PORTS[scheme]:
        netloc = f"{netloc}:{port}"

    canonical = urlunsplit((scheme, netloc, parts.path or "/", parts.query, ""))
    return unicodedata.normalize("NFC", canonical)


def url_source_id(user_id: uuid.UUID, canonical_url: str) -> uuid.UUID:
    """Return the deterministic URL ``source_id`` for a user and canonical URL."""
    return uuid.uuid5(URL_SOURCE_NAMESPACE, f"{user_id}:{canonical_url}")
