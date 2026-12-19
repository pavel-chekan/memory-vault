"""Unit tests for SSRF-hardened URL validation and address blocklists.

These tests are pure: they perform no DNS lookups or network I/O.
"""

import ipaddress

import httpx
import pytest

from memory_vault.content.extraction.errors import (
    RetryableExtractionError,
    TerminalExtractionError,
)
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
from memory_vault.content.extraction.web.urls import (
    ValidatedUrl,
    blocked_reason,
    validate_addresses,
    validate_url,
)
from memory_vault.content.urls import canonicalize_url

_BLOCKED_IPV4_ADDRESSES = [
    "0.1.2.3",
    "10.0.0.1",
    "100.64.0.1",
    "127.0.0.1",
    "169.254.169.254",
    "172.16.0.1",
    "192.0.0.1",
    "192.0.2.1",
    "192.88.99.1",
    "192.168.1.1",
    "198.18.0.1",
    "198.51.100.1",
    "203.0.113.1",
    "224.0.0.1",
    "240.0.0.1",
    "255.255.255.255",
]

_BLOCKED_IPV6_ADDRESSES = [
    "::",
    "::1",
    "fc00::1",
    "fd00::1",
    "fe80::1",
    "ff02::1",
    "2001:db8::1",
    "2001::1",
    "2002::1",
    "64:ff9b::7f00:1",
    "64:ff9b:1::1",
    "100::1",
]


def _expect_url_error(url: str, expected_code: str) -> TerminalExtractionError:
    with pytest.raises(TerminalExtractionError) as excinfo:
        validate_url(url)
    error = excinfo.value
    assert error.code == expected_code
    assert not isinstance(error, RetryableExtractionError)
    return error


def _expect_addresses_error(
    host: str,
    addresses: list[str],
    expected_code: str,
) -> TerminalExtractionError:
    with pytest.raises(TerminalExtractionError) as excinfo:
        validate_addresses(host, addresses)
    error = excinfo.value
    assert error.code == expected_code
    assert not isinstance(error, RetryableExtractionError)
    return error


# --- schemes --------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            "http://example.com",
            ValidatedUrl(
                url="http://example.com/",
                scheme="http",
                host="example.com",
                port=80,
                is_ip_literal=False,
            ),
        ),
        (
            "https://example.com",
            ValidatedUrl(
                url="https://example.com/",
                scheme="https",
                host="example.com",
                port=443,
                is_ip_literal=False,
            ),
        ),
        (
            "HTTP://EXAMPLE.COM/Path?Q=1",
            ValidatedUrl(
                url="http://example.com/Path?Q=1",
                scheme="http",
                host="example.com",
                port=80,
                is_ip_literal=False,
            ),
        ),
        (
            "HTTPS://Example.Com/Path#fragment",
            ValidatedUrl(
                url="https://example.com/Path",
                scheme="https",
                host="example.com",
                port=443,
                is_ip_literal=False,
            ),
        ),
    ],
)
def test_allowed_schemes_produce_canonical_url(raw: str, expected: ValidatedUrl) -> None:
    assert validate_url(raw) == expected


@pytest.mark.parametrize(
    "url",
    [
        "ftp://example.com/",
        "file:///etc/passwd",
        "data:text/plain,hello",
        "javascript:alert(1)",
        "ws://example.com/",
        "wss://example.com/",
        "//example.com/",
        "example.com/path",
        "/relative/path",
    ],
)
def test_unsupported_schemes_rejected(url: str) -> None:
    _expect_url_error(url, WEB_UNSUPPORTED_SCHEME)


# --- userinfo -------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "http://user:pass@example.com/",
        "http://user@example.com/",
        "http://example.com@127.0.0.1/",
        "http://@example.com/",
    ],
)
def test_userinfo_rejected(url: str) -> None:
    _expect_url_error(url, WEB_USERINFO_NOT_ALLOWED)


# --- ports ----------------------------------------------------------------


def test_absent_port_uses_scheme_default() -> None:
    assert validate_url("http://example.com/").port == 80
    assert validate_url("https://example.com/").port == 443


@pytest.mark.parametrize(
    ("raw", "expected_url", "expected_port"),
    [
        ("http://example.com:80/a", "http://example.com/a", 80),
        ("https://example.com:443/a", "https://example.com/a", 443),
    ],
)
def test_explicit_default_port_is_omitted(
    raw: str,
    expected_url: str,
    expected_port: int,
) -> None:
    result = validate_url(raw)
    assert result.url == expected_url
    assert result.port == expected_port


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com:8080/",
        "https://example.com:8080/",
        "https://example.com:80/",
        "http://example.com:443/",
    ],
)
def test_non_default_port_rejected(url: str) -> None:
    _expect_url_error(url, WEB_PORT_NOT_ALLOWED)


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com:abc/",
        "http://example.com:99999/",
        "http://example.com:-1/",
    ],
)
def test_malformed_port_rejected(url: str) -> None:
    _expect_url_error(url, WEB_URL_INVALID)


# --- length ---------------------------------------------------------------


def test_max_url_length_accepted() -> None:
    prefix = "https://example.com/"
    url = prefix + "a" * (4096 - len(prefix))
    assert len(url) == 4096

    result = validate_url(url)
    assert result.scheme == "https"
    assert result.host == "example.com"


def test_over_max_url_length_rejected() -> None:
    prefix = "https://example.com/"
    url = prefix + "a" * (4097 - len(prefix))
    assert len(url) == 4097

    _expect_url_error(url, WEB_URL_TOO_LONG)


# --- syntax ---------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "",
        "   ",
        "\t\n",
        "http://example.com\\path",
        "http:\\\\example.com",
        "http://example.com/a\tb",
        "http://example.com/a\nb",
        "http://example.com/a\rb",
        "http://example.com/\x00",
        "http://example.com/\x7f",
        "http://[::1/",
    ],
)
def test_invalid_syntax_rejected(url: str) -> None:
    _expect_url_error(url, WEB_URL_INVALID)


@pytest.mark.parametrize(
    "url",
    [
        "http://exa mple.com/",
        "http://",
        "http:///path",
        "http://./",
        "http://../",
    ],
)
def test_invalid_host_rejected(url: str) -> None:
    _expect_url_error(url, WEB_HOST_INVALID)


# --- fragment and query ---------------------------------------------------


def test_fragment_dropped_and_query_preserved() -> None:
    result = validate_url("https://example.com/path?a=1&b=2#section")
    assert result.url == "https://example.com/path?a=1&b=2"


# --- IDNA -----------------------------------------------------------------


def test_idn_host_is_ascii_pin_key() -> None:
    result = validate_url("https://bücher.example/x")
    assert result.host == "xn--bcher-kva.example"
    assert result.url == "https://bücher.example/x"
    assert result.port == 443
    assert result.is_ip_literal is False


def test_idna_matches_httpx_wire_host() -> None:
    # IDNA2008 consistency: the pin key must equal what httpx sends to httpcore.
    result = validate_url("https://faß.de/")
    assert result.host == httpx.URL("https://faß.de/").raw_host.decode("ascii")


def test_unicode_dot_blocked_hostname_is_caught_after_idna() -> None:
    _expect_url_error("http://foo。localhost/", WEB_HOST_BLOCKED)


# --- host labels ----------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "http://a..b/",
        "http://-foo.example/",
        "http://foo-.example/",
        "http://foo_bar.example/",
        "http://" + "a" * 64 + ".example/",
        "http://example.com../",
        "http://" + ".".join(["a" * 63] * 4) + "/",
    ],
)
def test_invalid_host_labels_rejected(url: str) -> None:
    _expect_url_error(url, WEB_HOST_INVALID)


def test_single_trailing_dot_is_stripped() -> None:
    result = validate_url("https://example.com./path")
    assert result.host == "example.com"
    assert result.url == "https://example.com/path"


# --- IPv4 literals --------------------------------------------------------


@pytest.mark.parametrize(
    "host",
    [
        "2130706433",
        "0x7f000001",
        "0177.0.0.1",
        "127.1",
        "127.0.0.1.",
        "0",
        "017700000001",
    ],
)
def test_obfuscated_loopback_ipv4_rejected(host: str) -> None:
    _expect_url_error(f"http://{host}/", WEB_BLOCKED_ADDRESS)


@pytest.mark.parametrize("address", _BLOCKED_IPV4_ADDRESSES)
def test_every_blocked_ipv4_range_rejected(address: str) -> None:
    assert blocked_reason(ipaddress.ip_address(address)) is not None
    error = _expect_url_error(f"http://{address}/path?token=secret", WEB_BLOCKED_ADDRESS)
    assert "token=secret" not in str(error)


@pytest.mark.parametrize("address", ["8.8.8.8", "1.1.1.1", "93.184.216.34"])
def test_public_ipv4_literals_allowed(address: str) -> None:
    assert blocked_reason(ipaddress.ip_address(address)) is None

    result = validate_url(f"https://{address}/")
    assert result.is_ip_literal is True
    assert result.host == address
    assert result.url == f"https://{address}/"


# --- IPv6 literals --------------------------------------------------------


@pytest.mark.parametrize(
    "host",
    [
        "::1",
        "::",
        "fc00::1",
        "fe80::1",
        "ff02::1",
        "2001:db8::1",
        "::ffff:127.0.0.1",
        "64:ff9b::7f00:1",
        "2002:7f00:1::",
    ],
)
def test_blocked_ipv6_literals_rejected(host: str) -> None:
    _expect_url_error(f"http://[{host}]/", WEB_BLOCKED_ADDRESS)


def test_ipv6_zone_id_rejected() -> None:
    _expect_url_error("http://[fe80::1%25eth0]/", WEB_HOST_INVALID)


@pytest.mark.parametrize("address", _BLOCKED_IPV6_ADDRESSES)
def test_every_blocked_ipv6_range_rejected(address: str) -> None:
    assert blocked_reason(ipaddress.ip_address(address)) is not None
    _expect_url_error(f"http://[{address}]/", WEB_BLOCKED_ADDRESS)


def test_public_ipv6_literal_allowed() -> None:
    address = "2606:4700:4700::1111"
    assert blocked_reason(ipaddress.ip_address(address)) is None

    result = validate_url(f"https://[{address}]/")
    assert result.is_ip_literal is True
    assert result.host == address


@pytest.mark.parametrize(
    "address",
    [
        "fec0::",
        "fec0::1",
        "feff:ffff:ffff:ffff:ffff:ffff:ffff:ffff",
    ],
)
def test_site_local_ipv6_networks_rejected(address: str) -> None:
    assert blocked_reason(ipaddress.ip_address(address)) is not None
    _expect_url_error(f"http://[{address}]/", WEB_BLOCKED_ADDRESS)


def test_ipv4_compatible_ipv6_address_rejected() -> None:
    address = "::127.0.0.1"
    assert blocked_reason(ipaddress.ip_address(address)) is not None
    _expect_url_error(f"http://[{address}]/", WEB_BLOCKED_ADDRESS)
    _expect_addresses_error("example.com", [address], WEB_BLOCKED_ADDRESS)


def test_public_ipv6_literal_still_accepted_after_new_blocks() -> None:
    result = validate_url("https://[2606:4700:4700::1111]/")
    assert result.is_ip_literal is True
    assert result.host == "2606:4700:4700::1111"


# --- blocked hostnames ----------------------------------------------------


@pytest.mark.parametrize(
    "host",
    [
        "localhost",
        "LOCALHOST",
        "localhost.",
        "foo.localhost",
        "localhost.localdomain",
        "ip6-localhost",
        "ip6-loopback",
        "metadata.google.internal",
        "metadata.goog",
    ],
)
def test_blocked_hostnames_rejected(host: str) -> None:
    _expect_url_error(f"http://{host}/", WEB_HOST_BLOCKED)


# --- validate_addresses ---------------------------------------------------


def test_validate_addresses_dedupes_preserving_order() -> None:
    result = validate_addresses(
        "example.com",
        ["93.184.216.34", "1.1.1.1", "93.184.216.34", "8.8.8.8"],
    )
    assert result == ["93.184.216.34", "1.1.1.1", "8.8.8.8"]


def test_validate_addresses_rejects_host_with_mixed_addresses() -> None:
    _expect_addresses_error(
        "example.com",
        ["93.184.216.34", "10.0.0.5"],
        WEB_BLOCKED_ADDRESS,
    )


def test_validate_addresses_rejects_ipv4_mapped_blocked_address() -> None:
    _expect_addresses_error(
        "example.com",
        ["::ffff:127.0.0.1"],
        WEB_BLOCKED_ADDRESS,
    )


def test_validate_addresses_empty_is_not_found() -> None:
    _expect_addresses_error("missing.example", [], WEB_DNS_NOT_FOUND)


def test_validate_addresses_invalid_entry_is_dns_failure() -> None:
    _expect_addresses_error("example.com", ["not-an-ip"], WEB_DNS_FAILURE)


def test_validate_addresses_rejects_scope_invalid_entry() -> None:
    _expect_addresses_error("example.com", ["999.999.999.999"], WEB_DNS_FAILURE)


# --- policy-free canonicalization parity ----------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        "http://example.com",
        "HTTPS://Example.COM/Path?Q=1",
        "http://example.com:80/",
        "https://example.com./x",
        "https://bücher.example/x",
        "https://[2606:4700:4700::1111]/",
        "http://93.184.216.34/",
    ],
)
def test_policy_free_canonicalizer_matches_validate_url_for_allowed_forms(raw: str) -> None:
    # Only policy-allowed forms are compared: validate_url rejects userinfo,
    # non-default ports, blocked hosts, zone identifiers/percent-encoded hosts,
    # and URLs exceeding MAX_URL_LENGTH by design. Scheme casing is not an
    # exclusion reason: validate_url lowercases the scheme, so HTTPS:// is
    # accepted.
    assert canonicalize_url(raw) == validate_url(raw).url
