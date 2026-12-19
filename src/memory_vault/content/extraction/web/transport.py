"""Pinned-address HTTP transport for SSRF-safe web retrieval.

``PinnedNetworkBackend`` replaces hostname resolution inside httpcore with a
lookup in an explicit ``pins`` mapping. The mapping is stored by reference so
the fetcher can update it per request hop; it maps the ASCII host that httpx
sends to httpcore to validated IP address strings. Hostnames, SNI and
certificate verification are preserved because only the TCP peer address is
substituted.

``PinnedAsyncHTTPTransport`` builds an ``httpcore.AsyncConnectionPool`` with
that backend, disables environment proxy settings and keep-alive/idle pooling.
"""

import logging
from collections.abc import Iterable, Mapping, Sequence

import httpcore
import httpx

# httpcore exposes no public name for its default backend. AutoBackend picks
# the AnyIO/Trio backend for the current async library, matching the pool
# default. Revisit on httpcore upgrades.
from httpcore._backends.auto import AutoBackend

SocketOption = (
    tuple[int, int, int] | tuple[int, int, bytes | bytearray] | tuple[int, int, None, int]
)

logger = logging.getLogger(__name__)


class PinnedNetworkBackend(httpcore.AsyncNetworkBackend):
    """Connect only to pre-validated IP addresses; never resolve DNS."""

    def __init__(
        self,
        pins: Mapping[str, Sequence[str]],
        *,
        fallback: httpcore.AsyncNetworkBackend | None = None,
    ) -> None:
        # Stored by reference: the fetcher mutates the mapping per hop.
        self._pins = pins
        self._fallback = fallback if fallback is not None else AutoBackend()

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,  # noqa: ASYNC109 - required by httpcore's signature
        local_address: str | None = None,
        socket_options: Iterable[SocketOption] | None = None,
    ) -> httpcore.AsyncNetworkStream:
        addresses = self._pins.get(host)
        if not addresses:
            raise httpcore.ConnectError(f"No pinned address for host {host}")

        last_error: Exception | None = None
        for address in addresses:
            # Debug log addresses only; never pair them with the hostname.
            logger.debug("Connecting to pinned address %s", address)
            try:
                return await self._fallback.connect_tcp(
                    address,
                    port,
                    timeout=timeout,
                    local_address=local_address,
                    socket_options=socket_options,
                )
            except (httpcore.ConnectError, httpcore.ConnectTimeout) as exc:
                last_error = exc

        assert last_error is not None
        raise last_error

    async def connect_unix_socket(
        self,
        path: str,
        timeout: float | None = None,  # noqa: ASYNC109 - required by httpcore's signature
        socket_options: Iterable[SocketOption] | None = None,
    ) -> httpcore.AsyncNetworkStream:
        raise httpcore.ConnectError("Unix domain sockets are not allowed")

    async def sleep(self, seconds: float) -> None:
        await self._fallback.sleep(seconds)


class PinnedAsyncHTTPTransport(httpx.AsyncHTTPTransport):
    """HTTP transport whose connections are pinned to validated IP addresses.

    ``pins`` is stored by reference, not copied: mutations made by the caller
    between hops are visible to the network backend.
    """

    def __init__(self, pins: Mapping[str, Sequence[str]]) -> None:
        # ``super().__init__`` builds an httpcore pool from the stock network
        # backend; that pool is immediately replaced below and discarded.
        super().__init__(
            verify=True,
            trust_env=False,
            http1=True,
            http2=False,
            retries=0,
            limits=httpx.Limits(
                max_connections=1,
                max_keepalive_connections=0,
                keepalive_expiry=0.0,
            ),
        )
        # ``_pool`` is a private httpx attribute pinned to httpx>=0.28,<1.0;
        # a compatibility test guards against changes to this attribute.
        self._pool = httpcore.AsyncConnectionPool(
            ssl_context=httpx.create_ssl_context(
                verify=True,
                cert=None,
                trust_env=False,
            ),
            max_connections=1,
            max_keepalive_connections=0,
            keepalive_expiry=0.0,
            http1=True,
            http2=False,
            retries=0,
            network_backend=PinnedNetworkBackend(pins),
        )
