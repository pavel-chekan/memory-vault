"""DNS resolution with bounded timeout and extraction error mapping.

``SystemResolver`` wraps ``loop.getaddrinfo`` so callers receive either a
deduplicated list of address strings or an ``ExtractionError`` with a stable
code. It deliberately does not validate addresses against the SSRF blocklists;
that remains the job of ``urls.validate_addresses``.

This module must not import ``httpx``.
"""

import asyncio
import socket
from typing import Final, Protocol

from memory_vault.content.extraction.errors import (
    RetryableExtractionError,
    TerminalExtractionError,
)
from memory_vault.content.extraction.web.errors import (
    WEB_DNS_FAILURE,
    WEB_DNS_NOT_FOUND,
    WEB_DNS_TEMPORARY,
    WEB_DNS_TIMEOUT,
)

DNS_TIMEOUT_SECONDS: Final[float] = 5.0

_NOT_FOUND_ERRNOS: Final[frozenset[int]] = frozenset({socket.EAI_NONAME, socket.EAI_NODATA})
_TEMPORARY_ERRNOS: Final[frozenset[int]] = frozenset({socket.EAI_AGAIN, socket.EAI_SYSTEM})


class Resolver(Protocol):
    """Async hostname resolver contract."""

    async def resolve(self, host: str, port: int) -> list[str]: ...


class SystemResolver:
    """Resolve hostnames via the event loop's system resolver."""

    def __init__(self, *, timeout: float = DNS_TIMEOUT_SECONDS) -> None:
        self._timeout = timeout

    async def resolve(self, host: str, port: int) -> list[str]:
        loop = asyncio.get_running_loop()
        try:
            async with asyncio.timeout(self._timeout):
                infos = await loop.getaddrinfo(
                    host,
                    port,
                    family=socket.AF_UNSPEC,
                    type=socket.SOCK_STREAM,
                    proto=socket.IPPROTO_TCP,
                )
        except TimeoutError as exc:
            raise RetryableExtractionError(
                WEB_DNS_TIMEOUT,
                f"DNS lookup timed out for host {host}",
            ) from exc
        except socket.gaierror as exc:
            if exc.errno in _NOT_FOUND_ERRNOS:
                raise TerminalExtractionError(
                    WEB_DNS_NOT_FOUND,
                    f"Host not found: {host}",
                ) from exc
            if exc.errno in _TEMPORARY_ERRNOS:
                raise RetryableExtractionError(
                    WEB_DNS_TEMPORARY,
                    f"Temporary DNS failure for host {host}",
                ) from exc
            raise TerminalExtractionError(
                WEB_DNS_FAILURE,
                f"DNS lookup failed for host {host}",
            ) from exc

        addresses: list[str] = []
        seen: set[str] = set()
        for _family, _type, _proto, _canonname, sockaddr in infos:
            raw_address = sockaddr[0]
            address = raw_address.split("%", 1)[0]
            if address not in seen:
                seen.add(address)
                addresses.append(address)

        if not addresses:
            raise TerminalExtractionError(
                WEB_DNS_NOT_FOUND,
                f"No addresses resolved for host {host}",
            )

        return addresses
