"""Pure tests for URL-only detection, canonicalization and URL source IDs."""

import hashlib
import uuid

import pytest

from memory_vault.content import normalize
from memory_vault.content.urls import (
    canonicalize_url,
    parse_url_only,
    url_source_id,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("https://example.com", "https://example.com/"),
        ("  HTTPS://Example.COM:443/a#frag  ", "https://example.com/a"),
        ("http://example.com:80/a?x=1", "http://example.com/a?x=1"),
        ("http://example.com:8080/a", "http://example.com:8080/a"),
        ("https://Example.COM./Path", "https://example.com/Path"),
        ("https://bücher.example/Straße", "https://bücher.example/Straße"),
        ("https://[2606:4700:4700::1111]/", "https://[2606:4700:4700::1111]/"),
        ("http://user:pass@example.com/x", "http://user:pass@example.com/x"),
        (
            "https://example.com/path?a=1&b=2#section",
            "https://example.com/path?a=1&b=2",
        ),
    ],
)
def test_canonicalize_url_positive(raw: str, expected: str) -> None:
    assert canonicalize_url(raw) == expected
    assert canonicalize_url(expected) == expected


def test_ipv6_zone_identifiers_are_preserved_verbatim() -> None:
    # urlsplit accepts %25-scoped IPv6 and preserves the zone in
    # parts.hostname; the previous canonicalizer lowercased the whole parsed
    # hostname, so _canonical_host reads the raw host from netloc and
    # normalizes only the address before '%'.
    uppercase_zone = canonicalize_url("https://[fe80::1%25Eth0]/")
    lowercase_zone = canonicalize_url("https://[fe80::1%25eth0]/")

    assert uppercase_zone == "https://[fe80::1%25Eth0]/"
    assert lowercase_zone == "https://[fe80::1%25eth0]/"
    assert uppercase_zone != lowercase_zone
    assert canonicalize_url(uppercase_zone) == uppercase_zone
    assert canonicalize_url(lowercase_zone) == lowercase_zone


def test_ipv6_zone_identifier_trailing_dot_is_not_stripped() -> None:
    canonical = canonicalize_url("https://[FE80::1%25eth0.]/")

    assert canonical == "https://[fe80::1%25eth0.]/"
    assert canonicalize_url(canonical) == canonical


def test_public_ipv6_literal_is_lowercased_and_bracketed() -> None:
    assert canonicalize_url("https://[2606:4700:4700::ABCD]/") == "https://[2606:4700:4700::abcd]/"


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "remember https://example.com",
        "https://a.example https://b.example",
        "https://example.com\nhttps://b.example",
        "(https://example.com)",
        "ftp://example.com/",
        "mailto:a@example.com",
        "ws://example.com",
        "example.com/x",
        "//example.com",
        "http://",
        "https://exa mple.com",
        "https://example.com/a\tb",
        "https://example.com/\x00",
        "https://example.com/\x7f",
        "https://example.com\\path",
        "http://[abc/",
        "https://example.com:99999/",
        "https://example.com../",
        "https://example.com...",
        "http://../",
        "http://./",
    ],
)
def test_parse_url_only_returns_none_for_non_url_text(text: str) -> None:
    assert parse_url_only(text) is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (" https://example.com/a#b ", "https://example.com/a"),
        ("https://example.com.", "https://example.com/"),
        ("HTTPS://Example.COM:443/a#frag", "https://example.com/a"),
        ("http://user:pass@example.com/x", "http://user:pass@example.com/x"),
        ("http://example.com:8080/a", "http://example.com:8080/a"),
        (
            "https://example.com/" + "a" * 4100,
            "https://example.com/" + "a" * 4100,
        ),
    ],
)
def test_parse_url_only_returns_canonical_url(text: str, expected: str) -> None:
    assert parse_url_only(text) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "https://example.com",
        "  HTTPS://Example.COM:443/a#frag  ",
        "http://example.com:80/a?x=1",
        "http://example.com:8080/a",
        "https://Example.COM./Path",
        "https://bücher.example/Straße",
        "https://[2606:4700:4700::1111]/",
        "https://[fe80::1%25Eth0]/",
        "https://[fe80::1%25eth0.]/",
        "http://user:pass@example.com/x",
        "https://example.com/path?a=1&b=2#section",
    ],
)
def test_canonicalize_url_is_idempotent_and_normalization_stable(raw: str) -> None:
    canonical = canonicalize_url(raw)

    assert canonicalize_url(canonical) == canonical
    assert normalize(canonical).content == canonical
    assert normalize(canonical).content_hash == hashlib.sha256(canonical.encode()).hexdigest()


def test_url_source_id_is_stable_for_equivalent_urls() -> None:
    user_id = uuid.UUID("11111111-2222-3333-4444-555555555555")

    canonical_first = parse_url_only("HTTPS://Example.COM:443/a#frag")
    canonical_second = parse_url_only("https://example.com/a")
    assert canonical_first is not None
    assert canonical_second is not None
    assert canonical_first == canonical_second == "https://example.com/a"

    from_first = url_source_id(user_id, canonical_first)
    from_second = url_source_id(user_id, canonical_second)

    assert from_first == from_second


def test_url_source_id_differs_for_different_users() -> None:
    user_a = uuid.UUID("11111111-2222-3333-4444-555555555555")
    user_b = uuid.UUID("66666666-7777-8888-9999-aaaaaaaaaaaa")
    canonical = canonicalize_url("https://example.com/a")

    assert url_source_id(user_a, canonical) != url_source_id(user_b, canonical)


def test_url_source_id_matches_fixed_namespace_value() -> None:
    user_id = uuid.UUID("11111111-2222-3333-4444-555555555555")

    assert url_source_id(user_id, "https://example.com/a") == uuid.UUID(
        "22739a37-8a9b-542e-ae6e-5f7e4733e02e"
    )


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        "ftp://example.com/",
        "mailto:a@example.com",
        "ws://example.com",
        "example.com/x",
        "//example.com",
        "http://",
        "https://exa mple.com",
        "https://example.com/a\tb",
        "https://example.com/\x00",
        "https://example.com/\x7f",
        "https://example.com\\path",
        "http://[abc/",
        "https://example.com:99999/",
        "https://example.com..",
        "https://example.com...",
        "http://../",
        "http://./",
    ],
)
def test_canonicalize_url_raises_value_error_for_non_urls(raw: str) -> None:
    with pytest.raises(ValueError):
        canonicalize_url(raw)
