"""Unit tests for the bounded DNS resolver.

The event loop's ``getaddrinfo`` is monkeypatched in every test; no real DNS,
network or socket I/O occurs.
"""

import asyncio
import os
import socket
import subprocess
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest

import memory_vault
from memory_vault.content.extraction.errors import (
    RetryableExtractionError,
    TerminalExtractionError,
)
from memory_vault.content.extraction.web.dns import (
    DNS_TIMEOUT_SECONDS,
    Resolver,
    SystemResolver,
)
from memory_vault.content.extraction.web.errors import (
    WEB_DNS_FAILURE,
    WEB_DNS_NOT_FOUND,
    WEB_DNS_TEMPORARY,
    WEB_DNS_TIMEOUT,
)

GetAddrInfo = Callable[..., Awaitable[list[Any]]]


def _install_getaddrinfo(monkeypatch: pytest.MonkeyPatch, fake: GetAddrInfo) -> None:
    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", fake)


def _ipv4(address: str, port: int) -> tuple[int, int, int, str, tuple[str, int]]:
    return (
        socket.AF_INET,
        socket.SOCK_STREAM,
        socket.IPPROTO_TCP,
        "",
        (address, port),
    )


def _ipv6(address: str, port: int) -> tuple[int, int, int, str, tuple[str, int, int, int]]:
    return (
        socket.AF_INET6,
        socket.SOCK_STREAM,
        socket.IPPROTO_TCP,
        "",
        (address, port, 0, 0),
    )


def _accepts_resolver(resolver: Resolver) -> Resolver:
    return resolver


def test_default_timeout_constant() -> None:
    assert DNS_TIMEOUT_SECONDS == 5.0


def test_system_resolver_satisfies_protocol() -> None:
    resolver = SystemResolver()
    assert _accepts_resolver(resolver) is resolver


async def test_resolve_dedupes_and_strips_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[tuple[str, int], dict[str, Any]]] = []

    async def fake(host: str, port: int, **kwargs: Any) -> list[Any]:
        calls.append(((host, port), kwargs))
        return [
            _ipv6("fe80::1%eth0", 443),
            _ipv6("fe80::1%en0", 443),
            _ipv6("2001:4860:4860::8888", 443),
            _ipv4("93.184.216.34", 443),
            _ipv4("93.184.216.34", 443),
        ]

    _install_getaddrinfo(monkeypatch, fake)

    result = await SystemResolver().resolve("example.com", 443)

    assert result == ["fe80::1", "2001:4860:4860::8888", "93.184.216.34"]
    assert calls == [
        (
            ("example.com", 443),
            {
                "family": socket.AF_UNSPEC,
                "type": socket.SOCK_STREAM,
                "proto": socket.IPPROTO_TCP,
            },
        )
    ]


@pytest.mark.parametrize("errno_value", [socket.EAI_NONAME, socket.EAI_NODATA])
async def test_gai_not_found_is_terminal(
    monkeypatch: pytest.MonkeyPatch,
    errno_value: int,
) -> None:
    async def fake(host: str, port: int, **kwargs: Any) -> list[Any]:
        raise socket.gaierror(errno_value, "not found")

    _install_getaddrinfo(monkeypatch, fake)

    with pytest.raises(TerminalExtractionError) as excinfo:
        await SystemResolver().resolve("missing.example", 443)

    assert excinfo.value.code == WEB_DNS_NOT_FOUND
    assert not isinstance(excinfo.value, RetryableExtractionError)


@pytest.mark.parametrize("errno_value", [socket.EAI_AGAIN, socket.EAI_SYSTEM])
async def test_gai_temporary_is_retryable(
    monkeypatch: pytest.MonkeyPatch,
    errno_value: int,
) -> None:
    async def fake(host: str, port: int, **kwargs: Any) -> list[Any]:
        raise socket.gaierror(errno_value, "try later")

    _install_getaddrinfo(monkeypatch, fake)

    with pytest.raises(RetryableExtractionError) as excinfo:
        await SystemResolver().resolve("slow.example", 443)

    assert excinfo.value.code == WEB_DNS_TEMPORARY
    assert not isinstance(excinfo.value, TerminalExtractionError)


async def test_gai_other_error_is_terminal_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake(host: str, port: int, **kwargs: Any) -> list[Any]:
        raise socket.gaierror(socket.EAI_FAIL, "unrecoverable")

    _install_getaddrinfo(monkeypatch, fake)

    with pytest.raises(TerminalExtractionError) as excinfo:
        await SystemResolver().resolve("broken.example", 443)

    assert excinfo.value.code == WEB_DNS_FAILURE
    assert not isinstance(excinfo.value, RetryableExtractionError)


async def test_timeout_is_retryable(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake(host: str, port: int, **kwargs: Any) -> list[Any]:
        await asyncio.sleep(10)
        return []

    _install_getaddrinfo(monkeypatch, fake)

    with pytest.raises(RetryableExtractionError) as excinfo:
        await SystemResolver(timeout=0.001).resolve("slow.example", 443)

    assert excinfo.value.code == WEB_DNS_TIMEOUT
    assert not isinstance(excinfo.value, TerminalExtractionError)


async def test_empty_result_is_not_found(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake(host: str, port: int, **kwargs: Any) -> list[Any]:
        return []

    _install_getaddrinfo(monkeypatch, fake)

    with pytest.raises(TerminalExtractionError) as excinfo:
        await SystemResolver().resolve("empty.example", 443)

    assert excinfo.value.code == WEB_DNS_NOT_FOUND
    assert not isinstance(excinfo.value, RetryableExtractionError)


async def test_cancelled_error_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    started = asyncio.Event()

    async def fake(host: str, port: int, **kwargs: Any) -> list[Any]:
        started.set()
        await asyncio.sleep(10)
        return []

    _install_getaddrinfo(monkeypatch, fake)

    task = asyncio.create_task(SystemResolver(timeout=10).resolve("example.com", 443))
    await started.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task


def test_dns_and_error_modules_import_no_network_dependencies() -> None:
    module_file = memory_vault.__file__
    assert module_file is not None
    src_dir = str(Path(module_file).resolve().parents[1])

    env = dict(os.environ)
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (src_dir, existing)))

    script = (
        "import sys\n"
        "import memory_vault.content.extraction.web.errors\n"
        "import memory_vault.content.extraction.web.dns\n"
        "assert 'httpx' not in sys.modules\n"
        "assert 'httpcore' not in sys.modules\n"
        "assert 'lxml' not in sys.modules\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
