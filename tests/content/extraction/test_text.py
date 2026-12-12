"""Unit tests for memory_vault.content.extraction.text.TextExtractor.

These tests are pure: no database, no network and no I/O. The extractor is
stateless, so tests construct a fresh instance per call via ``_extract``.
"""

import inspect
import json

import pytest

from memory_vault.content.extraction import (
    EmptyExtractionResult,
    ExtractionResult,
    ExtractorType,
    RetryableExtractionError,
    TerminalExtractionError,
    TextExtractor,
    TextInput,
)

# A URL can be followed by sentence punctuation. Closing brackets are the
# meaningful trailers; their opening counterparts cannot end a URL. ``]`` is
# only trimmed while unbalanced (see the IPv6 and balanced-bracket tests), so a
# single trailing ``]`` remains a valid case here.
_TRAILING_PUNCTUATION = [")", "]", "}", ",", ";", ":", "!", "?", ".", '"', "'", "\u00bb"]


async def _extract(text: str, *, title: str | None = None) -> ExtractionResult:
    """Run the extractor and narrow the result to a successful extraction."""
    result = await TextExtractor().extract(TextInput(text=text, title=title))
    assert isinstance(result, ExtractionResult)
    return result


# --- content and metadata -------------------------------------------------


async def test_plain_text() -> None:
    result = await _extract("Hello world")
    assert result.content == "Hello world"
    assert result.title is None
    assert result.metadata["links"] == []


async def test_title_passthrough() -> None:
    result = await _extract("x", title="My title")
    assert result.title == "My title"


async def test_multiple_paragraphs_preserved() -> None:
    result = await _extract("First paragraph.\n\nSecond paragraph.")
    assert result.content == "First paragraph.\n\nSecond paragraph."


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("a\r\nb", "a\nb"),
        ("a\rb", "a\nb"),
    ],
)
async def test_crlf_and_cr_normalized_to_lf(text: str, expected: str) -> None:
    assert (await _extract(text)).content == expected


async def test_internal_whitespace_collapsed() -> None:
    assert (await _extract("a  b\t\tc")).content == "a b c"


async def test_leading_indentation_preserved() -> None:
    # normalize() preserves the exact leading [ \t]* prefix and only collapses
    # whitespace runs inside the body (trailing whitespace is stripped). A full
    # strip() would wrongly remove the two leading spaces, so this contract is
    # asserted as-is.
    assert (await _extract("  a  b  ")).content == "  a b"


async def test_markdown_preserved_verbatim() -> None:
    text = (
        "# Heading\n\n"
        "Text with **bold** and `code`.\n\n"
        "- first item\n- second item\n\n"
        "```python\nprint('hi')\n```"
    )
    result = await _extract(text)
    assert result.content == text
    assert "# Heading" in result.content
    assert "**bold**" in result.content


async def test_case_and_punctuation_preserved() -> None:
    assert (await _extract("Mixed CASE, with: punctuation!")).content == (
        "Mixed CASE, with: punctuation!"
    )


# --- link collection ------------------------------------------------------


async def test_link_collected_without_altering_content() -> None:
    text = "see https://example.com/x."
    result = await _extract(text)
    assert result.content == text
    assert result.metadata["links"] == ["https://example.com/x"]


async def test_multiple_links_keep_order_and_dedupe() -> None:
    text = "https://b.example/2 then https://a.example/1 then https://b.example/2"
    result = await _extract(text)
    assert result.content == text
    assert result.metadata["links"] == ["https://b.example/2", "https://a.example/1"]


@pytest.mark.parametrize("punctuation", _TRAILING_PUNCTUATION)
async def test_trailing_punctuation_trimmed_from_link(punctuation: str) -> None:
    text = f"see https://example.com/x{punctuation}"
    result = await _extract(text)
    assert result.content == text
    assert result.metadata["links"] == ["https://example.com/x"]


async def test_balanced_parentheses_preserved() -> None:
    result = await _extract("https://en.wikipedia.org/wiki/Foo_(bar)")
    assert result.metadata["links"] == ["https://en.wikipedia.org/wiki/Foo_(bar)"]

    result = await _extract("(see https://example.com/x)")
    assert result.metadata["links"] == ["https://example.com/x"]


@pytest.mark.parametrize("url", ["http://[::1]", "http://[::1]:8080"])
async def test_ipv6_link_keeps_closing_bracket(url: str) -> None:
    # Regression: ``]`` used to be treated as unconditional trailing
    # punctuation, truncating IPv6 hosts.
    result = await _extract(url)

    assert result.content == url
    assert result.metadata["links"] == [url]


async def test_unbalanced_closing_bracket_trimmed() -> None:
    text = "see https://example.com/x]"
    result = await _extract(text)

    assert result.content == text
    assert result.metadata["links"] == ["https://example.com/x"]


async def test_balanced_brackets_preserved() -> None:
    text = "see https://example.com/x[]"
    result = await _extract(text)

    assert result.content == text
    assert result.metadata["links"] == ["https://example.com/x[]"]


async def test_uppercase_scheme_detected_and_casing_preserved() -> None:
    text = "HTTPS://example.com/Path"
    result = await _extract(text)

    assert result.content == text
    assert result.metadata["links"] == ["HTTPS://example.com/Path"]


@pytest.mark.parametrize(
    "text",
    [
        "https://.",
        "https://",
        "example.com",
        "ftp://example.com",
    ],
)
async def test_non_link_rejected(text: str) -> None:
    assert (await _extract(text)).metadata["links"] == []


async def test_links_capped_at_one_hundred() -> None:
    urls = [f"https://example.com/{index}" for index in range(150)]
    result = await _extract(" ".join(urls))
    links = result.metadata["links"]
    assert isinstance(links, list)
    assert len(links) == 100
    assert links[0] == urls[0]
    assert links[99] == urls[99]


# --- empty extraction -----------------------------------------------------


@pytest.mark.parametrize("text", ["", "   ", "\n\n\t", "\ufeff\x00", "\ufeff"])
async def test_empty_input_yields_explicit_empty_result(text: str) -> None:
    result = await TextExtractor().extract(TextInput(text=text))
    assert isinstance(result, EmptyExtractionResult)
    assert result.reason == "EMPTY_TEXT"
    assert result.metadata == {}


# --- input sanitation -----------------------------------------------------


async def test_one_leading_bom_and_all_nuls_removed() -> None:
    assert (await _extract("\ufeffHello")).content == "Hello"
    assert (await _extract("a\x00b")).content == "ab"
    # Exactly one BOM is removed: the second one is content.
    assert (await _extract("\ufeff\ufeffHello")).content == "\ufeffHello"


# --- error paths ----------------------------------------------------------


async def test_unpaired_surrogate_is_terminal_invalid_encoding() -> None:
    # normalize() hashes UTF-8 bytes, so an unpaired surrogate raises
    # UnicodeEncodeError there; the extractor must surface it as terminal.
    with pytest.raises(TerminalExtractionError) as excinfo:
        await TextExtractor().extract(TextInput(text="bad \ud800"))

    assert excinfo.value.code == "INVALID_TEXT_ENCODING"
    assert not isinstance(excinfo.value, RetryableExtractionError)


# --- invariants -----------------------------------------------------------


async def test_extraction_is_idempotent() -> None:
    first = await _extract("See https://a.example/1 and https://b.example/2.")
    second = await _extract(first.content)
    assert second.content == first.content
    assert second.metadata == first.metadata


async def test_extraction_is_deterministic() -> None:
    text = "a https://example.com/x"
    first = await TextExtractor().extract(TextInput(text=text))
    second = await TextExtractor().extract(TextInput(text=text))
    assert first == second


async def test_metadata_is_json_serializable() -> None:
    result = await _extract("https://a.example/1 https://b.example/2 https://c.example/3")
    payload = json.dumps(result.metadata)
    assert json.loads(payload) == {
        "links": [
            "https://a.example/1",
            "https://b.example/2",
            "https://c.example/3",
        ]
    }


def test_class_variables() -> None:
    assert TextExtractor.extractor_type is ExtractorType.TEXT
    assert TextExtractor.version == 1


async def test_extract_is_awaitable_without_patching() -> None:
    pending = TextExtractor().extract(TextInput(text="no I/O"))
    assert inspect.isawaitable(pending)
    result = await pending
    assert isinstance(result, ExtractionResult)
    assert result.content == "no I/O"
