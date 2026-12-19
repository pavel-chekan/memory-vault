"""SSRF-hardened URL validation and address blocklists.

``validate_url`` is synchronous and performs no DNS lookups. It normalises a
candidate URL, bounds it to http/https on the default port, rejects userinfo,
blocked hostnames and literal addresses in non-public ranges, and derives the
pin key exactly as ``httpx`` will hand it to ``httpcore`` (IDNA/ASCII form).

``validate_addresses`` applies the same address policy to DNS results, failing
the whole host when any resolved address is blocked.
"""

import ipaddress
import socket
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final
from urllib.parse import urlsplit, urlunsplit

import httpx

from memory_vault.content.extraction.errors import TerminalExtractionError
from memory_vault.content.extraction.web.errors import (
    WEB_BLOCKED_ADDRESS,
    WEB_DNS_FAILURE,
    WEB_DNS_NOT_FOUND,
    WEB_HOST_BLOCKED,
    WEB_HOST_INVALID,
    WEB_PORT_NOT_ALLOWED,
    WEB_UNSUPPORTED_SCHEME,
    WEB_URL_INVALID,
    WEB_URL_TOO_LONG,
    WEB_USERINFO_NOT_ALLOWED,
)

MAX_URL_LENGTH: Final[int] = 4096
ALLOWED_SCHEMES: Final[frozenset[str]] = frozenset({"http", "https"})
DEFAULT_PORTS: Final[dict[str, int]] = {"http": 80, "https": 443}
BLOCKED_HOSTNAMES: Final[frozenset[str]] = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "ip6-localhost",
        "ip6-loopback",
        "metadata.google.internal",
        "metadata.goog",
    }
)

_BLOCKED_IPV4_NETWORKS: Final[tuple[ipaddress.IPv4Network, ...]] = tuple(
    ipaddress.IPv4Network(cidr)
    for cidr in (
        "0.0.0.0/8",
        "10.0.0.0/8",
        "100.64.0.0/10",
        "127.0.0.0/8",
        "169.254.0.0/16",
        "172.16.0.0/12",
        "192.0.0.0/24",
        "192.0.2.0/24",
        "192.88.99.0/24",
        "192.168.0.0/16",
        "198.18.0.0/15",
        "198.51.100.0/24",
        "203.0.113.0/24",
        "224.0.0.0/4",
        "240.0.0.0/4",
        "255.255.255.255/32",
    )
)

_BLOCKED_IPV6_NETWORKS: Final[tuple[ipaddress.IPv6Network, ...]] = tuple(
    ipaddress.IPv6Network(cidr)
    for cidr in (
        "::/128",
        "::1/128",
        "::/96",
        "fc00::/7",
        "fe80::/10",
        "fec0::/10",
        "ff00::/8",
        "2001:db8::/32",
        "2001::/32",
        "2002::/16",
        "64:ff9b::/96",
        "64:ff9b:1::/48",
        "100::/64",
    )
)


@dataclass(frozen=True, slots=True)
class ValidatedUrl:
    """Canonical URL plus the host key used to pin the resolved address."""

    url: str
    scheme: str
    host: str
    port: int
    is_ip_literal: bool


def blocked_reason(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> str | None:
    """Return a short reason when ``ip`` must not be contacted, else ``None``."""
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped

    if isinstance(ip, ipaddress.IPv4Address):
        for ipv4_network in _BLOCKED_IPV4_NETWORKS:
            if ip in ipv4_network:
                return f"IPv4 address in blocked range {ipv4_network}"
    else:
        for ipv6_network in _BLOCKED_IPV6_NETWORKS:
            if ip in ipv6_network:
                return f"IPv6 address in blocked range {ipv6_network}"
        if ip.is_site_local:
            return "IPv6 site-local address is blocked"

    if not ip.is_global:
        return "address is not globally routable"

    return None


def validate_addresses(host: str, addresses: Sequence[str]) -> list[str]:
    """Validate every resolved address for ``host``.

    Returns the original address strings deduplicated in first-seen order. Any
    blocked address rejects the entire host; an allowed subset is never
    returned.
    """
    if not addresses:
        raise TerminalExtractionError(
            WEB_DNS_NOT_FOUND,
            f"No addresses resolved for host {host}",
        )

    result: list[str] = []
    seen: set[str] = set()
    for address in addresses:
        try:
            ip = ipaddress.ip_address(address)
        except ValueError as exc:
            raise TerminalExtractionError(
                WEB_DNS_FAILURE,
                f"Resolver returned an invalid address for host {host}",
            ) from exc

        reason = blocked_reason(ip)
        if reason is not None:
            raise TerminalExtractionError(
                WEB_BLOCKED_ADDRESS,
                f"Blocked address {address} for host {host}: {reason}",
            )

        if address not in seen:
            seen.add(address)
            result.append(address)

    return result


def validate_url(raw: str) -> ValidatedUrl:
    """Validate and canonicalise ``raw`` without performing any DNS lookup."""
    candidate = raw.strip()
    if not candidate:
        raise TerminalExtractionError(WEB_URL_INVALID, "URL is empty")

    if "\\" in candidate:
        raise TerminalExtractionError(WEB_URL_INVALID, "URL must not contain backslashes")

    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in candidate):
        raise TerminalExtractionError(WEB_URL_INVALID, "URL contains control characters")

    if len(candidate) > MAX_URL_LENGTH:
        raise TerminalExtractionError(
            WEB_URL_TOO_LONG,
            f"URL exceeds {MAX_URL_LENGTH} characters",
        )

    try:
        parts = urlsplit(candidate)
    except ValueError as exc:
        raise TerminalExtractionError(WEB_URL_INVALID, "URL is not well-formed") from exc

    scheme = parts.scheme.lower()
    if scheme not in ALLOWED_SCHEMES:
        raise TerminalExtractionError(
            WEB_UNSUPPORTED_SCHEME,
            f"Unsupported URL scheme: {scheme or '(none)'}",
        )

    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        raise TerminalExtractionError(
            WEB_USERINFO_NOT_ALLOWED,
            f"Userinfo is not allowed for {scheme} URLs",
        )

    hostname = parts.hostname
    if hostname is None:
        raise TerminalExtractionError(
            WEB_HOST_INVALID,
            f"URL has no host for scheme {scheme}",
        )
    if "%" in hostname:
        raise TerminalExtractionError(
            WEB_HOST_INVALID,
            f"Host {hostname} contains a zone identifier or percent-encoding for scheme {scheme}",
        )

    host = hostname[:-1] if hostname.endswith(".") else hostname
    host = host.lower()
    if not host:
        raise TerminalExtractionError(
            WEB_HOST_INVALID,
            f"Host is empty for scheme {scheme}",
        )
    if host in BLOCKED_HOSTNAMES or host.endswith(".localhost"):
        raise TerminalExtractionError(
            WEB_HOST_BLOCKED,
            f"Host is blocked: {scheme}://{host}",
        )

    ip: ipaddress.IPv4Address | ipaddress.IPv6Address | None = None
    is_ip_literal = False
    try:
        parsed_ip = ipaddress.ip_address(host)
    except ValueError:
        try:
            packed = socket.inet_aton(host)
        except OSError, ValueError:
            ip = None
        else:
            ip = ipaddress.IPv4Address(packed)
            is_ip_literal = True
    else:
        if isinstance(parsed_ip, ipaddress.IPv6Address):
            if parsed_ip.scope_id is not None:
                raise TerminalExtractionError(
                    WEB_HOST_INVALID,
                    f"Host scope identifiers are not allowed for scheme {scheme}",
                )
            if parsed_ip.ipv4_mapped is not None:
                parsed_ip = parsed_ip.ipv4_mapped
        ip = parsed_ip
        is_ip_literal = True

    if ip is not None:
        host = str(ip)

    try:
        explicit_port = parts.port
    except ValueError as exc:
        raise TerminalExtractionError(
            WEB_URL_INVALID,
            f"Invalid port for {scheme}://{host}",
        ) from exc

    default_port = DEFAULT_PORTS[scheme]
    if explicit_port is None:
        port = default_port
    elif explicit_port != default_port:
        raise TerminalExtractionError(
            WEB_PORT_NOT_ALLOWED,
            f"Only the default port is allowed for {scheme}://{host}",
        )
    else:
        port = explicit_port

    host_header = f"[{host}]" if isinstance(ip, ipaddress.IPv6Address) else host
    canonical_url = urlunsplit((scheme, host_header, parts.path or "/", parts.query, ""))

    # httpx is the exact parser httpcore receives the request from: deriving
    # the pin key from it avoids IDNA2003/IDNA2008 disagreement in the host
    # sent on the wire.
    try:
        parsed = httpx.URL(canonical_url)
    except Exception as exc:
        raise TerminalExtractionError(
            WEB_HOST_INVALID,
            f"Invalid host {host} for scheme {scheme}",
        ) from exc

    raw_host = parsed.raw_host
    if not raw_host:
        raise TerminalExtractionError(
            WEB_HOST_INVALID,
            f"Invalid host {host} for scheme {scheme}",
        )

    try:
        ascii_host = raw_host.decode("ascii")
    except UnicodeDecodeError as exc:
        raise TerminalExtractionError(
            WEB_HOST_INVALID,
            f"Invalid host {host} for scheme {scheme}",
        ) from exc

    parsed_port = parsed.port if parsed.port is not None else DEFAULT_PORTS.get(parsed.scheme)
    if parsed.scheme != scheme or parsed_port != port:
        raise TerminalExtractionError(
            WEB_HOST_INVALID,
            f"URL normalization mismatch for host {host} and scheme {scheme}",
        )

    if not ascii_host or len(ascii_host) > 253:
        raise TerminalExtractionError(
            WEB_HOST_INVALID,
            f"Invalid host length for {ascii_host or host} and scheme {scheme}",
        )
    if ascii_host in BLOCKED_HOSTNAMES or ascii_host.endswith(".localhost"):
        raise TerminalExtractionError(
            WEB_HOST_BLOCKED,
            f"Host is blocked: {scheme}://{ascii_host}",
        )

    if is_ip_literal:
        if ip is None or ascii_host != str(ip):
            raise TerminalExtractionError(
                WEB_HOST_INVALID,
                f"IP literal normalization mismatch for {ascii_host} and scheme {scheme}",
            )
    else:
        _validate_dns_host(ascii_host, scheme)

    if ip is not None:
        reason = blocked_reason(ip)
        if reason is not None:
            raise TerminalExtractionError(
                WEB_BLOCKED_ADDRESS,
                f"Blocked address {host}: {reason}",
            )

    return ValidatedUrl(
        url=canonical_url,
        scheme=scheme,
        host=ascii_host,
        port=port,
        is_ip_literal=is_ip_literal,
    )


def _validate_dns_host(host: str, scheme: str) -> None:
    """Reject hosts whose ASCII labels cannot be valid DNS names."""
    for label in host.split("."):
        if (
            not label
            or len(label) > 63
            or label.startswith("-")
            or label.endswith("-")
            or any(not (("a" <= ch <= "z") or ("0" <= ch <= "9") or ch == "-") for ch in label)
        ):
            raise TerminalExtractionError(
                WEB_HOST_INVALID,
                f"Invalid host {host} for scheme {scheme}",
            )
