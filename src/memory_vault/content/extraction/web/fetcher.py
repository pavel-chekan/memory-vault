"""SSRF-safe HTTP fetching with pinned DNS, bounded sizes and bounded time.

Each ``fetch`` call owns a fresh pin table and a fresh ``httpx.AsyncClient`` so
concurrent fetches never share resolved addresses or connections. DNS is
resolved and validated per hop; the validated addresses are pinned into the
pinned transport so the connection goes to an address that was checked and not
to whatever a second lookup might return (DNS rebinding).

Redirects are followed manually, with every target re-validated by
``validate_url``; downgrades from ``https`` to ``http`` and redirect loops are
rejected. Response bodies are streamed with a hard byte cap and limited content
types. Every transport failure is mapped to a stable extraction error code;
raw ``httpx`` exceptions never escape this module.
"""

import asyncio
import ssl
from dataclasses import dataclass
from typing import Final, Protocol
from urllib.parse import urljoin

import httpx

from memory_vault.content.extraction.errors import (
    ExtractionError,
    RetryableExtractionError,
    TerminalExtractionError,
)
from memory_vault.content.extraction.web.dns import Resolver, SystemResolver
from memory_vault.content.extraction.web.errors import (
    WEB_CONNECT_ERROR,
    WEB_CONNECT_TIMEOUT,
    WEB_DECODING_ERROR,
    WEB_HEADERS_TOO_LARGE,
    WEB_HOST_INVALID,
    WEB_HTTP_CLIENT_ERROR,
    WEB_HTTP_ERROR,
    WEB_HTTP_RATE_LIMITED,
    WEB_HTTP_REQUEST_TIMEOUT,
    WEB_HTTP_SERVER_ERROR,
    WEB_HTTP_STATUS,
    WEB_POOL_TIMEOUT,
    WEB_PROTOCOL_ERROR,
    WEB_PROXY_ERROR,
    WEB_READ_TIMEOUT,
    WEB_REDIRECT_INSECURE,
    WEB_REDIRECT_INVALID,
    WEB_REDIRECT_LOOP,
    WEB_REQUEST_INVALID,
    WEB_RESPONSE_TOO_LARGE,
    WEB_TLS_ERROR,
    WEB_TOO_MANY_REDIRECTS,
    WEB_TOTAL_TIMEOUT,
    WEB_UNSUPPORTED_CONTENT_TYPE,
    WEB_UNSUPPORTED_SCHEME,
    WEB_URL_INVALID,
    WEB_WRITE_TIMEOUT,
)
from memory_vault.content.extraction.web.transport import PinnedAsyncHTTPTransport
from memory_vault.content.extraction.web.urls import (
    ValidatedUrl,
    validate_addresses,
    validate_url,
)

MAX_REDIRECTS: Final[int] = 5
MAX_BODY_BYTES: Final[int] = 5 * 1024 * 1024
MAX_HEADER_BYTES: Final[int] = 64 * 1024
TOTAL_TIMEOUT_SECONDS: Final[float] = 30.0
ALLOWED_CONTENT_TYPES: Final[frozenset[str]] = frozenset({"text/html", "application/xhtml+xml"})
REDIRECT_STATUSES: Final[frozenset[int]] = frozenset({301, 302, 303, 307, 308})
USER_AGENT: Final[str] = "MemoryVaultBot/0.1"
REQUEST_HEADERS: Final[dict[str, str]] = {
    "User-Agent": USER_AGENT,
    "Accept": "text/html, application/xhtml+xml;q=0.9",
    "Accept-Encoding": "identity",
}
DEFAULT_TIMEOUT: Final[httpx.Timeout] = httpx.Timeout(connect=5.0, read=10.0, write=10.0, pool=5.0)

_ALLOWED_CONTENT_ENCODINGS: Final[frozenset[str]] = frozenset({"identity", "gzip", "deflate"})


@dataclass(frozen=True, slots=True)
class FetchedPage:
    """A fetched response after redirects, validation and size limiting."""

    final_url: str
    status_code: int
    content_type: str
    charset: str | None
    body: bytes


class PageFetcher(Protocol):
    """Async web page fetch contract."""

    async def fetch(self, url: str) -> FetchedPage: ...


def _has_ssl_error(exc: BaseException) -> bool:
    """Return whether an ``ssl.SSLError`` appears anywhere in the exception chain."""
    stack: list[BaseException] = [exc]
    seen: set[int] = set()
    while stack:
        current = stack.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, ssl.SSLError):
            return True
        if current.__cause__ is not None:
            stack.append(current.__cause__)
        if current.__context__ is not None:
            stack.append(current.__context__)
    return False


def _map_httpx_error(exc: httpx.HTTPError | httpx.InvalidURL) -> ExtractionError:
    """Convert an ``httpx`` failure into an extraction error (never raw httpx)."""
    if isinstance(exc, httpx.InvalidURL):
        return TerminalExtractionError(WEB_URL_INVALID, "HTTP client rejected the URL")
    if isinstance(exc, httpx.UnsupportedProtocol):
        return TerminalExtractionError(WEB_UNSUPPORTED_SCHEME, "Unsupported URL scheme")
    if isinstance(exc, httpx.LocalProtocolError):
        return TerminalExtractionError(WEB_REQUEST_INVALID, "Request could not be encoded")
    if isinstance(exc, httpx.ConnectTimeout):
        return RetryableExtractionError(WEB_CONNECT_TIMEOUT, "Connection timed out")
    if isinstance(exc, httpx.ReadTimeout):
        return RetryableExtractionError(WEB_READ_TIMEOUT, "Reading the response timed out")
    if isinstance(exc, httpx.WriteTimeout):
        return RetryableExtractionError(WEB_WRITE_TIMEOUT, "Sending the request timed out")
    if isinstance(exc, httpx.PoolTimeout):
        return RetryableExtractionError(WEB_POOL_TIMEOUT, "Connection pool timed out")
    if isinstance(exc, httpx.ConnectError):
        if _has_ssl_error(exc):
            return TerminalExtractionError(WEB_TLS_ERROR, "TLS verification failed")
        return RetryableExtractionError(WEB_CONNECT_ERROR, "Connection failed")
    if isinstance(exc, (httpx.RemoteProtocolError, httpx.ReadError, httpx.WriteError)):
        return RetryableExtractionError(WEB_PROTOCOL_ERROR, "HTTP protocol error")
    if isinstance(exc, httpx.DecodingError):
        return TerminalExtractionError(WEB_DECODING_ERROR, "Response body could not be decoded")
    if isinstance(exc, httpx.ProxyError):
        return TerminalExtractionError(WEB_PROXY_ERROR, "Proxy error")
    return RetryableExtractionError(WEB_HTTP_ERROR, "HTTP transport error")


async def _safe_aclose(response: httpx.Response) -> None:
    """Close a response without letting a cleanup error mask the primary result."""
    try:
        await response.aclose()
    except httpx.HTTPError:
        pass


def _parse_content_type(value: str | None) -> tuple[str, str | None]:
    """Return ``(media_type, charset)`` from a ``Content-Type`` header value."""
    if value is None:
        return "", None
    parts = value.split(";")
    media_type = parts[0].strip().lower()
    charset: str | None = None
    for parameter in parts[1:]:
        name, sep, raw_value = parameter.partition("=")
        if not sep or name.strip().lower() != "charset":
            continue
        candidate = raw_value.strip()
        if len(candidate) >= 2 and candidate[0] == candidate[-1] and candidate[0] in "\"'":
            candidate = candidate[1:-1]
        candidate = candidate.strip().lower()
        if candidate:
            charset = candidate
            break
    return media_type, charset


class WebPageFetcher:
    """Fetch a validated web page with per-hop pinned DNS and bounded I/O."""

    def __init__(
        self,
        *,
        resolver: Resolver | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout: httpx.Timeout | None = None,
        total_timeout: float = TOTAL_TIMEOUT_SECONDS,
        max_redirects: int = MAX_REDIRECTS,
        max_body_bytes: int = MAX_BODY_BYTES,
        max_header_bytes: int = MAX_HEADER_BYTES,
    ) -> None:
        self._resolver: Resolver = resolver if resolver is not None else SystemResolver()
        self._transport = transport
        self._timeout = timeout if timeout is not None else DEFAULT_TIMEOUT
        self._total_timeout = total_timeout
        self._max_redirects = max_redirects
        self._max_body_bytes = max_body_bytes
        self._max_header_bytes = max_header_bytes

    async def fetch(self, url: str) -> FetchedPage:
        """Fetch ``url``, following validated redirects to a bounded body."""
        pins: dict[str, list[str]] = {}
        transport: httpx.AsyncBaseTransport = (
            PinnedAsyncHTTPTransport(pins) if self._transport is None else self._transport
        )

        try:
            async with asyncio.timeout(self._total_timeout):
                async with httpx.AsyncClient(
                    transport=transport,
                    follow_redirects=False,
                    trust_env=False,
                    timeout=self._timeout,
                    headers=REQUEST_HEADERS,
                    cookies=None,
                ) as client:
                    return await self._fetch(client, transport, url, pins)
        except TimeoutError as exc:
            raise RetryableExtractionError(
                WEB_TOTAL_TIMEOUT,
                f"Fetch exceeded the total deadline of {self._total_timeout} seconds",
            ) from exc

    async def _fetch(
        self,
        client: httpx.AsyncClient,
        transport: httpx.AsyncBaseTransport,
        url: str,
        pins: dict[str, list[str]],
    ) -> FetchedPage:
        current = validate_url(url)
        visited: set[str] = set()

        for _ in range(self._max_redirects + 1):
            if current.url in visited:
                raise TerminalExtractionError(
                    WEB_REDIRECT_LOOP,
                    "Redirect loop detected",
                )
            visited.add(current.url)

            addresses = await self._resolve(current)
            pins[current.host] = addresses

            try:
                request = client.build_request("GET", current.url)
                response = await transport.handle_async_request(request)
            except (httpx.HTTPError, httpx.InvalidURL) as exc:
                raise _map_httpx_error(exc) from exc
            response.request = request

            if response.status_code in REDIRECT_STATUSES:
                location = response.headers.get("location")
                await _safe_aclose(response)
                if location is None or not location.strip():
                    raise TerminalExtractionError(
                        WEB_REDIRECT_INVALID,
                        "Redirect response is missing a Location header",
                    )
                try:
                    next_url = validate_url(urljoin(current.url, location.strip()))
                except TerminalExtractionError as exc:
                    if exc.code in (WEB_URL_INVALID, WEB_HOST_INVALID):
                        raise TerminalExtractionError(
                            WEB_REDIRECT_INVALID,
                            "Redirect Location header is invalid",
                        ) from exc
                    raise
                except (ValueError, UnicodeError) as exc:
                    raise TerminalExtractionError(
                        WEB_REDIRECT_INVALID,
                        "Redirect Location header is invalid",
                    ) from exc
                if current.scheme == "https" and next_url.scheme == "http":
                    raise TerminalExtractionError(
                        WEB_REDIRECT_INSECURE,
                        "Redirect from https to http is not allowed",
                    )
                current = next_url
                continue

            return await self._read_response(response, current)

        raise TerminalExtractionError(
            WEB_TOO_MANY_REDIRECTS,
            f"Exceeded the maximum of {self._max_redirects} redirects",
        )

    async def _resolve(self, current: ValidatedUrl) -> list[str]:
        if current.is_ip_literal:
            return [current.host]
        raw_addresses = await self._resolver.resolve(current.host, current.port)
        return validate_addresses(current.host, raw_addresses)

    async def _read_response(
        self,
        response: httpx.Response,
        current: ValidatedUrl,
    ) -> FetchedPage:
        try:
            header_bytes = sum(len(key) + len(value) + 4 for key, value in response.headers.raw)
            if header_bytes > self._max_header_bytes:
                raise TerminalExtractionError(
                    WEB_HEADERS_TOO_LARGE,
                    f"Response headers exceed {self._max_header_bytes} bytes",
                )

            status = response.status_code
            if status in (204, 205):
                return FetchedPage(
                    final_url=current.url,
                    status_code=status,
                    content_type="",
                    charset=None,
                    body=b"",
                )
            if status == 206:
                raise TerminalExtractionError(
                    WEB_HTTP_STATUS,
                    "Partial content responses are not supported",
                )
            if 200 <= status <= 299:
                pass
            elif status == 408:
                raise RetryableExtractionError(
                    WEB_HTTP_REQUEST_TIMEOUT,
                    "Server reported a request timeout",
                )
            elif status == 429:
                raise RetryableExtractionError(
                    WEB_HTTP_RATE_LIMITED,
                    "Server rate limited the request",
                )
            elif 400 <= status <= 499:
                raise TerminalExtractionError(
                    WEB_HTTP_CLIENT_ERROR,
                    f"Server returned HTTP {status}",
                )
            elif 500 <= status <= 599:
                raise RetryableExtractionError(
                    WEB_HTTP_SERVER_ERROR,
                    f"Server returned HTTP {status}",
                )
            else:
                raise TerminalExtractionError(
                    WEB_HTTP_STATUS,
                    f"Unsupported HTTP status {status}",
                )

            content_type, charset = _parse_content_type(response.headers.get("content-type"))
            if not content_type or content_type not in ALLOWED_CONTENT_TYPES:
                raise TerminalExtractionError(
                    WEB_UNSUPPORTED_CONTENT_TYPE,
                    f"Unsupported content type: {content_type or '(missing)'}",
                )

            content_encoding = response.headers.get("content-encoding")
            if (
                content_encoding is not None
                and content_encoding.strip().lower() not in _ALLOWED_CONTENT_ENCODINGS
            ):
                raise TerminalExtractionError(
                    WEB_DECODING_ERROR,
                    f"Unsupported content encoding: {content_encoding.strip()}",
                )

            raw_length = response.headers.get("content-length")
            if raw_length is not None:
                try:
                    content_length = int(raw_length)
                except ValueError:
                    content_length = None
                if content_length is not None and content_length > self._max_body_bytes:
                    raise TerminalExtractionError(
                        WEB_RESPONSE_TOO_LARGE,
                        f"Response body exceeds {self._max_body_bytes} bytes",
                    )

            buffer = bytearray()
            try:
                async for chunk in response.aiter_bytes():
                    buffer.extend(chunk)
                    if len(buffer) > self._max_body_bytes:
                        raise TerminalExtractionError(
                            WEB_RESPONSE_TOO_LARGE,
                            f"Response body exceeds {self._max_body_bytes} bytes",
                        )
            except httpx.HTTPError as exc:
                raise _map_httpx_error(exc) from exc

            return FetchedPage(
                final_url=current.url,
                status_code=status,
                content_type=content_type,
                charset=charset,
                body=bytes(buffer),
            )
        finally:
            await _safe_aclose(response)
