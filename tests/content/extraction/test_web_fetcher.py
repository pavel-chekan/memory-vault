"""Unit tests for the SSRF-safe web page fetcher.

Every test injects a ``FakeResolver`` or a monkeypatched loop resolver and an
``httpx.MockTransport``; an autouse fixture turns any real
``socket.getaddrinfo`` call into an assertion failure, so no DNS or network I/O
can occur.
"""

import asyncio
import gzip
import socket
import ssl
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

import httpx
import pytest

from memory_vault.content.extraction.errors import (
    RetryableExtractionError,
    TerminalExtractionError,
)
from memory_vault.content.extraction.web.dns import SystemResolver
from memory_vault.content.extraction.web.errors import (
    WEB_BLOCKED_ADDRESS,
    WEB_CONNECT_ERROR,
    WEB_CONNECT_TIMEOUT,
    WEB_DECODING_ERROR,
    WEB_DNS_NOT_FOUND,
    WEB_DNS_TIMEOUT,
    WEB_HEADERS_TOO_LARGE,
    WEB_HOST_BLOCKED,
    WEB_HTTP_CLIENT_ERROR,
    WEB_HTTP_ERROR,
    WEB_HTTP_RATE_LIMITED,
    WEB_HTTP_REQUEST_TIMEOUT,
    WEB_HTTP_SERVER_ERROR,
    WEB_HTTP_STATUS,
    WEB_POOL_TIMEOUT,
    WEB_PORT_NOT_ALLOWED,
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
    WEB_USERINFO_NOT_ALLOWED,
    WEB_WRITE_TIMEOUT,
)
from memory_vault.content.extraction.web.fetcher import (
    ALLOWED_CONTENT_TYPES,
    MAX_BODY_BYTES,
    MAX_HEADER_BYTES,
    MAX_REDIRECTS,
    REDIRECT_STATUSES,
    REQUEST_HEADERS,
    TOTAL_TIMEOUT_SECONDS,
    USER_AGENT,
    FetchedPage,
    WebPageFetcher,
)

PUBLIC_IP = "93.184.216.34"
PRIVATE_IP = "10.0.0.5"


@pytest.fixture(autouse=True)
def _no_real_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("real socket.getaddrinfo call attempted")

    monkeypatch.setattr(socket, "getaddrinfo", fail)


class FakeResolver:
    """Deterministic resolver with per-host results, sequences and calls log."""

    def __init__(
        self,
        mapping: dict[str, list[str]] | None = None,
        *,
        sequence: dict[str, list[list[str]]] | None = None,
    ) -> None:
        self.mapping = mapping or {}
        self.sequence = {
            host: [list(values) for values in responses]
            for host, responses in (sequence or {}).items()
        }
        self.calls: list[tuple[str, int]] = []

    async def resolve(self, host: str, port: int) -> list[str]:
        self.calls.append((host, port))
        if host in self.sequence:
            return self.sequence[host].pop(0)
        return list(self.mapping.get(host, []))


class TrackingStream(httpx.AsyncByteStream):
    """Async body stream that records whether it was iterated or closed."""

    def __init__(self, chunks: list[bytes]) -> None:
        self.chunks = chunks
        self.iterated = False
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        self.iterated = True
        for chunk in self.chunks:
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


Handler = Callable[[httpx.Request], httpx.Response | Awaitable[httpx.Response]]


def _install_transport(handler: Handler) -> tuple[httpx.MockTransport, list[httpx.Request]]:
    requests: list[httpx.Request] = []

    def wrapped(request: httpx.Request) -> httpx.Response | Awaitable[httpx.Response]:
        requests.append(request)
        return handler(request)

    return httpx.MockTransport(wrapped), requests


def _public_resolver() -> FakeResolver:
    return FakeResolver({"example.com": [PUBLIC_IP], "other.example": [PUBLIC_IP]})


def _html_response(body: bytes = b"<html><body>ok</body></html>") -> httpx.Response:
    return httpx.Response(
        200,
        headers={"Content-Type": "text/html; charset=utf-8"},
        content=body,
    )


async def _expect_terminal(
    fetcher: WebPageFetcher,
    url: str,
    code: str,
) -> TerminalExtractionError:
    with pytest.raises(TerminalExtractionError) as excinfo:
        await fetcher.fetch(url)
    assert excinfo.value.code == code
    assert not isinstance(excinfo.value, RetryableExtractionError)
    return excinfo.value


async def _expect_retryable(
    fetcher: WebPageFetcher,
    url: str,
    code: str,
) -> RetryableExtractionError:
    with pytest.raises(RetryableExtractionError) as excinfo:
        await fetcher.fetch(url)
    assert excinfo.value.code == code
    assert not isinstance(excinfo.value, TerminalExtractionError)
    return excinfo.value


# --- constants ------------------------------------------------------------


def test_fetcher_constants() -> None:
    assert MAX_REDIRECTS == 5
    assert MAX_BODY_BYTES == 5 * 1024 * 1024
    assert MAX_HEADER_BYTES == 64 * 1024
    assert TOTAL_TIMEOUT_SECONDS == 30.0
    assert ALLOWED_CONTENT_TYPES == frozenset({"text/html", "application/xhtml+xml"})
    assert REDIRECT_STATUSES == frozenset({301, 302, 303, 307, 308})
    assert USER_AGENT == "MemoryVaultBot/0.1"
    assert REQUEST_HEADERS["User-Agent"] == USER_AGENT
    assert REQUEST_HEADERS["Accept-Encoding"] == "identity"


# --- success and content types -------------------------------------------


async def test_fetch_success_returns_page_fields() -> None:
    resolver = _public_resolver()
    transport, requests = _install_transport(
        lambda request: httpx.Response(
            200,
            headers={"Content-Type": "text/html; charset=utf-8"},
            content=b"<html><body>Hello</body></html>",
        )
    )
    fetcher = WebPageFetcher(resolver=resolver, transport=transport)

    page = await fetcher.fetch("https://example.com/page")

    assert page == FetchedPage(
        final_url="https://example.com/page",
        status_code=200,
        content_type="text/html",
        charset="utf-8",
        body=b"<html><body>Hello</body></html>",
    )
    assert resolver.calls == [("example.com", 443)]
    assert len(requests) == 1
    assert requests[0].method == "GET"
    assert requests[0].url == httpx.URL("https://example.com/page")


async def test_fetch_parses_quoted_charset_case_insensitively() -> None:
    transport, _ = _install_transport(
        lambda request: httpx.Response(
            200,
            headers={"Content-Type": ' TEXT/HTML ; Charset="UTF-8" '},
            content=b"ok",
        )
    )
    fetcher = WebPageFetcher(resolver=_public_resolver(), transport=transport)

    page = await fetcher.fetch("https://example.com/")

    assert page.content_type == "text/html"
    assert page.charset == "utf-8"


async def test_fetch_without_charset_returns_none() -> None:
    transport, _ = _install_transport(
        lambda request: httpx.Response(
            200,
            headers={"Content-Type": "application/xhtml+xml"},
            content=b"ok",
        )
    )
    fetcher = WebPageFetcher(resolver=_public_resolver(), transport=transport)

    page = await fetcher.fetch("https://example.com/")

    assert page.content_type == "application/xhtml+xml"
    assert page.charset is None


@pytest.mark.parametrize(
    "content_type",
    [None, "text/plain", "application/pdf", "text/plain; charset=utf-8"],
)
async def test_unsupported_content_type_is_terminal(content_type: str | None) -> None:
    headers = {} if content_type is None else {"Content-Type": content_type}
    transport, _ = _install_transport(
        lambda request: httpx.Response(200, headers=headers, content=b"data")
    )
    fetcher = WebPageFetcher(resolver=_public_resolver(), transport=transport)

    await _expect_terminal(fetcher, "https://example.com/", WEB_UNSUPPORTED_CONTENT_TYPE)


# --- HTTP status mapping --------------------------------------------------


@pytest.mark.parametrize("status", [204, 205])
async def test_empty_body_statuses_return_empty_page(status: int) -> None:
    transport, _ = _install_transport(lambda request: httpx.Response(status))
    fetcher = WebPageFetcher(resolver=_public_resolver(), transport=transport)

    page = await fetcher.fetch("https://example.com/")

    assert page == FetchedPage(
        final_url="https://example.com/",
        status_code=status,
        content_type="",
        charset=None,
        body=b"",
    )


@pytest.mark.parametrize("status", [206, 304, 403, 404, 410, 199, 300])
async def test_terminal_http_statuses(status: int) -> None:
    transport, _ = _install_transport(
        lambda request: httpx.Response(
            status,
            headers={"Content-Type": "text/html"},
            content=b"",
        )
    )
    fetcher = WebPageFetcher(resolver=_public_resolver(), transport=transport)

    expected = WEB_HTTP_CLIENT_ERROR if status in (403, 404, 410) else WEB_HTTP_STATUS
    await _expect_terminal(fetcher, "https://example.com/", expected)


@pytest.mark.parametrize(
    ("status", "expected_code"),
    [
        (408, WEB_HTTP_REQUEST_TIMEOUT),
        (429, WEB_HTTP_RATE_LIMITED),
        (500, WEB_HTTP_SERVER_ERROR),
        (503, WEB_HTTP_SERVER_ERROR),
    ],
)
async def test_retryable_http_statuses(status: int, expected_code: str) -> None:
    transport, _ = _install_transport(
        lambda request: httpx.Response(
            status,
            headers={"Content-Type": "text/html"},
            content=b"",
        )
    )
    fetcher = WebPageFetcher(resolver=_public_resolver(), transport=transport)

    await _expect_retryable(fetcher, "https://example.com/", expected_code)


# --- body and header size limits -----------------------------------------


async def test_content_length_over_cap_fails_without_reading_body() -> None:
    stream = TrackingStream([b"x"])
    transport, _ = _install_transport(
        lambda request: httpx.Response(
            200,
            headers={"Content-Type": "text/html", "Content-Length": "100"},
            stream=stream,
        )
    )
    fetcher = WebPageFetcher(
        resolver=_public_resolver(),
        transport=transport,
        max_body_bytes=10,
    )

    await _expect_terminal(fetcher, "https://example.com/", WEB_RESPONSE_TOO_LARGE)

    assert stream.iterated is False
    assert stream.closed is True


async def test_streamed_body_over_cap_is_terminal() -> None:
    stream = TrackingStream([b"123456", b"78901"])
    transport, _ = _install_transport(
        lambda request: httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            stream=stream,
        )
    )
    fetcher = WebPageFetcher(
        resolver=_public_resolver(),
        transport=transport,
        max_body_bytes=10,
    )

    await _expect_terminal(fetcher, "https://example.com/", WEB_RESPONSE_TOO_LARGE)

    assert stream.iterated is True
    assert stream.closed is True


async def test_gzip_body_is_decoded_then_capped() -> None:
    compressed = gzip.compress(b"x" * 1000)
    assert len(compressed) < 100
    transport, _ = _install_transport(
        lambda request: httpx.Response(
            200,
            headers={
                "Content-Type": "text/html",
                "Content-Encoding": "gzip",
            },
            content=compressed,
        )
    )
    fetcher = WebPageFetcher(
        resolver=_public_resolver(),
        transport=transport,
        max_body_bytes=100,
    )

    await _expect_terminal(fetcher, "https://example.com/", WEB_RESPONSE_TOO_LARGE)


async def test_gzip_body_within_cap_is_decoded() -> None:
    transport, _ = _install_transport(
        lambda request: httpx.Response(
            200,
            headers={"Content-Type": "text/html", "Content-Encoding": "gzip"},
            content=gzip.compress(b"hello"),
        )
    )
    fetcher = WebPageFetcher(resolver=_public_resolver(), transport=transport)

    page = await fetcher.fetch("https://example.com/")

    assert page.body == b"hello"


async def test_invalid_gzip_body_maps_to_decoding_error() -> None:
    transport, _ = _install_transport(
        lambda request: httpx.Response(
            200,
            headers={"Content-Type": "text/html", "Content-Encoding": "gzip"},
            content=b"not gzip bytes",
        )
    )
    fetcher = WebPageFetcher(resolver=_public_resolver(), transport=transport)

    await _expect_terminal(fetcher, "https://example.com/", WEB_DECODING_ERROR)


async def test_unsupported_content_encoding_is_decoding_error() -> None:
    transport, _ = _install_transport(
        lambda request: httpx.Response(
            200,
            headers={"Content-Type": "text/html", "Content-Encoding": "br"},
            content=b"data",
        )
    )
    fetcher = WebPageFetcher(resolver=_public_resolver(), transport=transport)

    await _expect_terminal(fetcher, "https://example.com/", WEB_DECODING_ERROR)


async def test_headers_over_cap_are_terminal() -> None:
    transport, _ = _install_transport(
        lambda request: httpx.Response(
            200,
            headers={"Content-Type": "text/html", "X-Long": "a" * 200},
            content=b"ok",
        )
    )
    fetcher = WebPageFetcher(
        resolver=_public_resolver(),
        transport=transport,
        max_header_bytes=100,
    )

    await _expect_terminal(fetcher, "https://example.com/", WEB_HEADERS_TOO_LARGE)


# --- redirects ------------------------------------------------------------


@pytest.mark.parametrize(
    ("location", "expected_final_url"),
    [
        ("https://other.example/next", "https://other.example/next"),
        ("/next", "https://example.com/next"),
        ("//other.example/next", "https://other.example/next"),
        ("/next#fragment", "https://example.com/next"),
    ],
)
async def test_redirects_are_resolved_and_followed(
    location: str,
    expected_final_url: str,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/start":
            return httpx.Response(302, headers={"Location": location})
        return _html_response(b"<html><body>done</body></html>")

    resolver = _public_resolver()
    transport, requests = _install_transport(handler)
    fetcher = WebPageFetcher(resolver=resolver, transport=transport)

    page = await fetcher.fetch("https://example.com/start")

    assert page.final_url == expected_final_url
    assert page.status_code == 200
    assert page.body == b"<html><body>done</body></html>"
    assert len(requests) == 2
    assert len(resolver.calls) == 2
    assert requests[1].url == httpx.URL(expected_final_url)


@pytest.mark.parametrize("status", sorted(REDIRECT_STATUSES))
async def test_all_redirect_statuses_are_followed(status: int) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/":
            return httpx.Response(status, headers={"Location": "/next"})
        return _html_response()

    transport, requests = _install_transport(handler)
    fetcher = WebPageFetcher(resolver=_public_resolver(), transport=transport)

    page = await fetcher.fetch("https://example.com/")

    assert page.final_url == "https://example.com/next"
    assert len(requests) == 2


async def test_too_many_redirects_is_terminal() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        step = int(request.url.path.lstrip("/") or "0")
        return httpx.Response(302, headers={"Location": f"/{step + 1}"})

    transport, requests = _install_transport(handler)
    fetcher = WebPageFetcher(
        resolver=_public_resolver(),
        transport=transport,
        max_redirects=2,
    )

    await _expect_terminal(fetcher, "https://example.com/0", WEB_TOO_MANY_REDIRECTS)

    assert len(requests) == 3


async def test_redirect_loop_is_terminal() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        target = "/b" if request.url.path == "/a" else "/a"
        return httpx.Response(302, headers={"Location": target})

    transport, requests = _install_transport(handler)
    fetcher = WebPageFetcher(resolver=_public_resolver(), transport=transport)

    await _expect_terminal(fetcher, "https://example.com/a", WEB_REDIRECT_LOOP)

    assert len(requests) == 2


async def test_https_to_http_redirect_is_rejected() -> None:
    transport, requests = _install_transport(
        lambda request: httpx.Response(
            302,
            headers={"Location": "http://example.com/plain"},
        )
    )
    fetcher = WebPageFetcher(resolver=_public_resolver(), transport=transport)

    await _expect_terminal(fetcher, "https://example.com/", WEB_REDIRECT_INSECURE)

    assert len(requests) == 1


@pytest.mark.parametrize(
    ("location", "expected_code"),
    [
        ("file:///etc/passwd", WEB_UNSUPPORTED_SCHEME),
        ("http://user@example.com/", WEB_USERINFO_NOT_ALLOWED),
        ("https://example.com:8080/", WEB_PORT_NOT_ALLOWED),
        ("http://127.0.0.1/", WEB_BLOCKED_ADDRESS),
        ("http://localhost/", WEB_HOST_BLOCKED),
    ],
)
async def test_redirect_target_is_revalidated(
    location: str,
    expected_code: str,
) -> None:
    transport, requests = _install_transport(
        lambda request: httpx.Response(302, headers={"Location": location})
    )
    fetcher = WebPageFetcher(resolver=_public_resolver(), transport=transport)

    await _expect_terminal(fetcher, "https://example.com/", expected_code)

    assert len(requests) == 1


@pytest.mark.parametrize("headers", [{}, {"Location": ""}, {"Location": "   "}])
async def test_missing_or_empty_location_is_terminal(headers: dict[str, str]) -> None:
    transport, requests = _install_transport(lambda request: httpx.Response(302, headers=headers))
    fetcher = WebPageFetcher(resolver=_public_resolver(), transport=transport)

    await _expect_terminal(fetcher, "https://example.com/", WEB_REDIRECT_INVALID)

    assert len(requests) == 1


@pytest.mark.parametrize(
    "location",
    [
        "http://[abc/",
        "http://[::1",
        "http://example.com:abc/",
        "http://999.999.999.999/",
    ],
)
async def test_malformed_redirect_location_is_terminal_redirect_invalid(
    location: str,
) -> None:
    transport, requests = _install_transport(
        lambda request: httpx.Response(302, headers={"Location": location})
    )
    fetcher = WebPageFetcher(resolver=_public_resolver(), transport=transport)

    await _expect_terminal(fetcher, "https://example.com/", WEB_REDIRECT_INVALID)

    assert len(requests) == 1


# --- DNS and rebinding ----------------------------------------------------


async def test_dns_not_found_is_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_getaddrinfo(host: str, port: int, **kwargs: Any) -> list[Any]:
        raise socket.gaierror(socket.EAI_NONAME, "not found")

    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", fake_getaddrinfo)
    transport, requests = _install_transport(lambda request: _html_response())
    fetcher = WebPageFetcher(resolver=SystemResolver(), transport=transport)

    await _expect_terminal(fetcher, "https://example.com/", WEB_DNS_NOT_FOUND)

    assert requests == []


async def test_dns_timeout_is_retryable(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_getaddrinfo(host: str, port: int, **kwargs: Any) -> list[Any]:
        await asyncio.sleep(10)
        return []

    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", fake_getaddrinfo)
    transport, requests = _install_transport(lambda request: _html_response())
    fetcher = WebPageFetcher(
        resolver=SystemResolver(timeout=0.001),
        transport=transport,
    )

    await _expect_retryable(fetcher, "https://example.com/", WEB_DNS_TIMEOUT)

    assert requests == []


async def test_mixed_public_and_private_addresses_rejected_without_request() -> None:
    resolver = FakeResolver({"example.com": [PUBLIC_IP, PRIVATE_IP]})
    transport, requests = _install_transport(lambda request: _html_response())
    fetcher = WebPageFetcher(resolver=resolver, transport=transport)

    await _expect_terminal(fetcher, "https://example.com/", WEB_BLOCKED_ADDRESS)

    assert requests == []


async def test_all_private_addresses_rejected_without_request() -> None:
    resolver = FakeResolver({"example.com": [PRIVATE_IP, "127.0.0.1"]})
    transport, requests = _install_transport(lambda request: _html_response())
    fetcher = WebPageFetcher(resolver=resolver, transport=transport)

    await _expect_terminal(fetcher, "https://example.com/", WEB_BLOCKED_ADDRESS)

    assert requests == []


async def test_empty_address_list_is_not_found_without_request() -> None:
    resolver = FakeResolver({"example.com": []})
    transport, requests = _install_transport(lambda request: _html_response())
    fetcher = WebPageFetcher(resolver=resolver, transport=transport)

    await _expect_terminal(fetcher, "https://example.com/", WEB_DNS_NOT_FOUND)

    assert requests == []


async def test_dns_rebinding_on_redirect_is_blocked_before_second_request() -> None:
    resolver = FakeResolver(
        sequence={"example.com": [[PUBLIC_IP], [PRIVATE_IP]]},
    )
    transport, requests = _install_transport(
        lambda request: httpx.Response(
            302,
            headers={"Location": "https://example.com/again"},
        )
    )
    fetcher = WebPageFetcher(resolver=resolver, transport=transport)

    await _expect_terminal(fetcher, "https://example.com/", WEB_BLOCKED_ADDRESS)

    assert len(resolver.calls) == 2
    assert len(requests) == 1


# --- timeouts and transport errors ---------------------------------------


@pytest.mark.parametrize(
    ("error_class", "expected_code"),
    [
        (httpx.ConnectTimeout, WEB_CONNECT_TIMEOUT),
        (httpx.ReadTimeout, WEB_READ_TIMEOUT),
        (httpx.WriteTimeout, WEB_WRITE_TIMEOUT),
        (httpx.PoolTimeout, WEB_POOL_TIMEOUT),
    ],
)
async def test_timeout_errors_are_retryable(
    error_class: type[httpx.TimeoutException],
    expected_code: str,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise error_class("timed out")

    transport, _ = _install_transport(handler)
    fetcher = WebPageFetcher(resolver=_public_resolver(), transport=transport)

    await _expect_retryable(fetcher, "https://example.com/", expected_code)


async def test_total_deadline_maps_to_retryable_total_timeout() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(10)
        return _html_response()

    transport, _ = _install_transport(handler)
    fetcher = WebPageFetcher(
        resolver=_public_resolver(),
        transport=transport,
        total_timeout=0.01,
    )

    await _expect_retryable(fetcher, "https://example.com/", WEB_TOTAL_TIMEOUT)


async def test_connect_error_with_ssl_cause_is_terminal_tls_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        error = httpx.ConnectError("handshake failed")
        error.__cause__ = ssl.SSLError("bad certificate")
        raise error

    transport, _ = _install_transport(handler)
    fetcher = WebPageFetcher(resolver=_public_resolver(), transport=transport)

    await _expect_terminal(fetcher, "https://example.com/", WEB_TLS_ERROR)


async def test_connect_error_with_ssl_context_is_terminal_tls_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        try:
            raise ssl.SSLError("bad certificate")
        except ssl.SSLError:
            raise httpx.ConnectError("handshake failed") from None

    transport, _ = _install_transport(handler)
    fetcher = WebPageFetcher(resolver=_public_resolver(), transport=transport)

    await _expect_terminal(fetcher, "https://example.com/", WEB_TLS_ERROR)


async def test_plain_connect_error_is_retryable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    transport, _ = _install_transport(handler)
    fetcher = WebPageFetcher(resolver=_public_resolver(), transport=transport)

    await _expect_retryable(fetcher, "https://example.com/", WEB_CONNECT_ERROR)


@pytest.mark.parametrize(
    ("error", "expected_code", "terminal"),
    [
        (httpx.RemoteProtocolError("bad"), WEB_PROTOCOL_ERROR, False),
        (httpx.ReadError("bad"), WEB_PROTOCOL_ERROR, False),
        (httpx.WriteError("bad"), WEB_PROTOCOL_ERROR, False),
        (httpx.DecodingError("bad"), WEB_DECODING_ERROR, True),
        (httpx.HTTPError("bad"), WEB_HTTP_ERROR, False),
        (httpx.LocalProtocolError("bad"), WEB_REQUEST_INVALID, True),
        (httpx.InvalidURL("bad"), WEB_URL_INVALID, True),
        (httpx.UnsupportedProtocol("bad"), WEB_UNSUPPORTED_SCHEME, True),
        (httpx.ProxyError("bad"), WEB_PROXY_ERROR, True),
    ],
)
async def test_transport_errors_are_mapped(
    error: Exception,
    expected_code: str,
    terminal: bool,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise error

    transport, _ = _install_transport(handler)
    fetcher = WebPageFetcher(resolver=_public_resolver(), transport=transport)

    if terminal:
        await _expect_terminal(fetcher, "https://example.com/", expected_code)
    else:
        await _expect_retryable(fetcher, "https://example.com/", expected_code)


# --- header hygiene and cancellation -------------------------------------


async def test_request_headers_are_hygienic_and_cookies_are_never_forwarded() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/":
            return httpx.Response(
                302,
                headers={
                    "Location": "/next",
                    "Set-Cookie": "session=secret; Path=/",
                },
            )
        return _html_response()

    transport, requests = _install_transport(handler)
    fetcher = WebPageFetcher(resolver=_public_resolver(), transport=transport)

    page = await fetcher.fetch("https://example.com/")

    assert page.final_url == "https://example.com/next"
    assert len(requests) == 2
    for request in requests:
        assert request.headers["user-agent"] == "MemoryVaultBot/0.1"
        assert request.headers["accept-encoding"] == "identity"
        assert "cookie" not in request.headers
        assert "authorization" not in request.headers
        assert "proxy-authorization" not in request.headers


async def test_cancelled_error_propagates() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        raise asyncio.CancelledError

    transport, requests = _install_transport(handler)
    fetcher = WebPageFetcher(resolver=_public_resolver(), transport=transport)

    with pytest.raises(asyncio.CancelledError):
        await fetcher.fetch("https://example.com/")

    assert len(requests) == 1


# --- IP literals ----------------------------------------------------------


@pytest.mark.parametrize(
    ("url", "expected_final_url"),
    [
        ("https://93.184.216.34/path", "https://93.184.216.34/path"),
        ("https://[2606:4700:4700::1111]/", "https://[2606:4700:4700::1111]/"),
    ],
)
async def test_ip_literal_url_skips_dns_resolution(
    url: str,
    expected_final_url: str,
) -> None:
    resolver = FakeResolver()
    transport, requests = _install_transport(lambda request: _html_response(b"literal"))
    fetcher = WebPageFetcher(resolver=resolver, transport=transport)

    page = await fetcher.fetch(url)

    assert page.final_url == expected_final_url
    assert page.body == b"literal"
    assert resolver.calls == []
    assert len(requests) == 1
