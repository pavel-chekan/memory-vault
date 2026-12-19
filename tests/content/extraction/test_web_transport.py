"""Unit tests for the pinned-address httpcore backend and httpx transport.

A fake inner ``httpcore.AsyncNetworkBackend`` records every call and returns a
stub stream; no sockets, DNS or network I/O occur.
"""

import logging
import socket
from typing import Any

import httpcore
import httpx
import pytest

from memory_vault.content.extraction.web import transport as transport_module
from memory_vault.content.extraction.web.transport import (
    PinnedAsyncHTTPTransport,
    PinnedNetworkBackend,
)


@pytest.fixture(autouse=True)
def _no_real_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("real DNS lookup attempted")

    monkeypatch.setattr(socket, "getaddrinfo", fail)


class _StubStream(httpcore.AsyncNetworkStream):
    """Marker stream; tests only assert identity."""


class _RecordingBackend(httpcore.AsyncNetworkBackend):
    def __init__(
        self,
        *,
        stream: httpcore.AsyncNetworkStream,
        failures: dict[str, Exception] | None = None,
    ) -> None:
        self.stream = stream
        self.failures = failures or {}
        self.tcp_calls: list[tuple[str, int, float | None, str | None, Any]] = []
        self.unix_calls: list[str] = []
        self.sleep_calls: list[float] = []

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,  # noqa: ASYNC109 - required by httpcore's signature
        local_address: str | None = None,
        socket_options: Any = None,
    ) -> httpcore.AsyncNetworkStream:
        self.tcp_calls.append((host, port, timeout, local_address, socket_options))
        failure = self.failures.get(host)
        if failure is not None:
            raise failure
        return self.stream

    async def connect_unix_socket(
        self,
        path: str,
        timeout: float | None = None,  # noqa: ASYNC109 - required by httpcore's signature
        socket_options: Any = None,
    ) -> httpcore.AsyncNetworkStream:
        self.unix_calls.append(path)
        raise AssertionError("pinned backend must not delegate unix sockets")

    async def sleep(self, seconds: float) -> None:
        self.sleep_calls.append(seconds)


async def test_connect_tcp_uses_pinned_address_instead_of_hostname() -> None:
    stream = _StubStream()
    backend = _RecordingBackend(stream=stream)
    pinned = PinnedNetworkBackend({"example.com": ["93.184.216.34"]}, fallback=backend)

    result = await pinned.connect_tcp("example.com", 443)

    assert result is stream
    assert backend.tcp_calls == [("93.184.216.34", 443, None, None, None)]


async def test_connect_tcp_tries_pins_in_order_and_forwards_options() -> None:
    stream = _StubStream()
    first_error = httpcore.ConnectError("first pin refused")
    backend = _RecordingBackend(
        stream=stream,
        failures={"93.184.216.35": first_error},
    )
    pinned = PinnedNetworkBackend(
        {"example.com": ["93.184.216.35", "93.184.216.34"]},
        fallback=backend,
    )
    options = [(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)]

    result = await pinned.connect_tcp(
        "example.com",
        443,
        timeout=1.5,
        local_address="127.0.0.1",
        socket_options=options,
    )

    assert result is stream
    assert [call[0] for call in backend.tcp_calls] == ["93.184.216.35", "93.184.216.34"]
    assert all(call[1] == 443 for call in backend.tcp_calls)
    assert all(call[2] == 1.5 for call in backend.tcp_calls)
    assert all(call[3] == "127.0.0.1" for call in backend.tcp_calls)
    assert all(call[4] == options for call in backend.tcp_calls)


async def test_connect_tcp_retries_next_pin_after_connect_timeout() -> None:
    stream = _StubStream()
    timeout_error = httpcore.ConnectTimeout("first pin timed out")
    backend = _RecordingBackend(
        stream=stream,
        failures={"93.184.216.35": timeout_error},
    )
    pinned = PinnedNetworkBackend(
        {"example.com": ["93.184.216.35", "93.184.216.34"]},
        fallback=backend,
    )

    result = await pinned.connect_tcp("example.com", 443)

    assert result is stream
    assert [call[0] for call in backend.tcp_calls] == ["93.184.216.35", "93.184.216.34"]


async def test_connect_tcp_reraises_last_error_when_all_pins_fail() -> None:
    second_error = httpcore.ConnectTimeout("second pin timed out")
    backend = _RecordingBackend(
        stream=_StubStream(),
        failures={
            "10.0.0.1": httpcore.ConnectError("first pin refused"),
            "10.0.0.2": second_error,
        },
    )
    pinned = PinnedNetworkBackend(
        {"example.com": ["10.0.0.1", "10.0.0.2"]},
        fallback=backend,
    )

    with pytest.raises(httpcore.ConnectTimeout) as excinfo:
        await pinned.connect_tcp("example.com", 443)

    assert excinfo.value is second_error
    assert len(backend.tcp_calls) == 2


@pytest.mark.parametrize("pins", [{}, {"example.com": []}])
async def test_missing_or_empty_pins_raise_connect_error_without_fallback(
    pins: dict[str, list[str]],
) -> None:
    backend = _RecordingBackend(stream=_StubStream())
    pinned = PinnedNetworkBackend(pins, fallback=backend)

    with pytest.raises(httpcore.ConnectError):
        await pinned.connect_tcp("example.com", 443)

    assert backend.tcp_calls == []


async def test_connect_unix_socket_is_rejected() -> None:
    backend = _RecordingBackend(stream=_StubStream())
    pinned = PinnedNetworkBackend({}, fallback=backend)

    with pytest.raises(httpcore.ConnectError):
        await pinned.connect_unix_socket("/tmp/example.sock")

    assert backend.unix_calls == []


async def test_sleep_delegates_to_fallback() -> None:
    backend = _RecordingBackend(stream=_StubStream())
    pinned = PinnedNetworkBackend({}, fallback=backend)

    await pinned.sleep(0.25)

    assert backend.sleep_calls == [0.25]


async def test_pinned_address_logged_at_debug_without_hostname(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger="memory_vault.content.extraction.web.transport")
    backend = _RecordingBackend(stream=_StubStream())
    pinned = PinnedNetworkBackend({"example.com": ["93.184.216.34"]}, fallback=backend)

    await pinned.connect_tcp("example.com", 443)

    records = [
        record
        for record in caplog.records
        if record.name == "memory_vault.content.extraction.web.transport"
    ]
    assert records
    assert all(record.levelno == logging.DEBUG for record in records)
    assert any("93.184.216.34" in record.getMessage() for record in records)
    assert all("example.com" not in record.getMessage() for record in records)


async def test_pinned_transport_builds_pool_with_pinned_backend() -> None:
    pins = {"example.com": ["93.184.216.34"]}
    transport = PinnedAsyncHTTPTransport(pins)
    try:
        pool = transport._pool
        assert isinstance(pool, httpcore.AsyncConnectionPool)
        assert isinstance(pool._network_backend, PinnedNetworkBackend)
        # Pins are stored by reference so the fetcher can update them per hop.
        assert pool._network_backend._pins is pins
    finally:
        await transport.aclose()


_HTTP_RESPONSE = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nContent-Type: text/html\r\n\r\nhi"


class _HttpResponseStream(httpcore.AsyncNetworkStream):
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    async def read(
        self,
        max_bytes: int,
        timeout: float | None = None,  # noqa: ASYNC109 - required by httpcore's signature
    ) -> bytes:
        if not self._payload:
            return b""
        chunk = self._payload[:max_bytes]
        self._payload = self._payload[max_bytes:]
        return chunk

    async def write(
        self,
        buffer: bytes,
        timeout: float | None = None,  # noqa: ASYNC109 - required by httpcore's signature
    ) -> None:
        return None

    async def aclose(self) -> None:
        return None


class _RecordingPinnedBackend(httpcore.AsyncNetworkBackend):
    def __init__(self) -> None:
        self.tcp_calls: list[tuple[str, int]] = []
        self.unix_calls: list[str] = []

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,  # noqa: ASYNC109 - required by httpcore's signature
        local_address: str | None = None,
        socket_options: Any = None,
    ) -> httpcore.AsyncNetworkStream:
        self.tcp_calls.append((host, port))
        return _HttpResponseStream(_HTTP_RESPONSE)

    async def connect_unix_socket(
        self,
        path: str,
        timeout: float | None = None,  # noqa: ASYNC109 - required by httpcore's signature
        socket_options: Any = None,
    ) -> httpcore.AsyncNetworkStream:
        self.unix_calls.append(path)
        raise AssertionError("pinned backend must not use unix sockets")

    async def sleep(self, seconds: float) -> None:
        return None


def _install_recording_backend(monkeypatch: pytest.MonkeyPatch) -> _RecordingPinnedBackend:
    backend = _RecordingPinnedBackend()
    monkeypatch.setattr(transport_module, "AutoBackend", lambda: backend)
    return backend


async def test_pinned_transport_connects_to_pinned_address_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = _install_recording_backend(monkeypatch)
    transport = PinnedAsyncHTTPTransport({"example.com": ["93.184.216.34"]})

    async with httpx.AsyncClient(transport=transport, trust_env=False) as client:
        response = await client.get("http://example.com/")

    assert response.status_code == 200
    assert response.content == b"hi"
    assert backend.tcp_calls == [("93.184.216.34", 80)]
    assert all(host != "example.com" for host, _ in backend.tcp_calls)


async def test_pinned_transport_ip_literal_connects_to_pinned_ip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = _install_recording_backend(monkeypatch)
    transport = PinnedAsyncHTTPTransport({"93.184.216.34": ["93.184.216.34"]})

    async with httpx.AsyncClient(transport=transport, trust_env=False) as client:
        response = await client.get("http://93.184.216.34/")

    assert response.status_code == 200
    assert response.content == b"hi"
    assert backend.tcp_calls == [("93.184.216.34", 80)]


async def test_pinned_transport_fails_closed_with_empty_pins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = _install_recording_backend(monkeypatch)
    transport = PinnedAsyncHTTPTransport({})

    async with httpx.AsyncClient(transport=transport, trust_env=False) as client:
        with pytest.raises(httpx.ConnectError):
            await client.get("http://example.com/")

    assert backend.tcp_calls == []
    assert backend.unix_calls == []
