"""Tests for memory_vault.content.normalizer."""

import hashlib
import re
from dataclasses import FrozenInstanceError

import pytest

from memory_vault.content import NormalizedContent, normalize

EMPTY_HASH = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


def test_crlf_conversion() -> None:
    result = normalize("a\r\nb\rc\nd")
    assert result.content == "a\nb\nc\nd"


def test_multiple_spaces_collapse() -> None:
    result = normalize("a    b")
    assert result.content == "a b"


def test_tabs_collapse() -> None:
    result = normalize("a\t\tb")
    assert result.content == "a b"


def test_mixed_whitespace_run_collapse() -> None:
    result = normalize("a  \t  b\t c")
    assert result.content == "a b c"


def test_blank_line_with_whitespace_and_trailing_newline() -> None:
    result = normalize("a   \nb\t \n")
    assert result.content == "a\nb"


def test_leading_indentation_preserved() -> None:
    assert normalize("    indented").content == "    indented"
    assert normalize("\tTabbed line").content == "\tTabbed line"
    assert normalize("  - nested list item").content == "  - nested list item"


def test_single_blank_line_preserved() -> None:
    text = "paragraph one\n\nparagraph two"
    assert normalize(text).content == text


def test_blank_run_collapse() -> None:
    assert normalize("a\n\n\n\nb").content == "a\n\nb"
    assert normalize("a\n  \n\t\nb").content == "a\n\nb"


def test_blank_lines_strip_and_collapse() -> None:
    assert normalize("\n\n  \na\nb\n \n\t\n").content == "a\nb"


def test_trailing_newline_stripped() -> None:
    assert normalize("a\n").content == "a"
    assert normalize("\n").content == ""


def test_markdown_document_unchanged() -> None:
    text = (
        "# Title\n\n"
        "- item one\n- item two\n\n"
        "> blockquote\n\n"
        "[link](https://example.com)\n\n"
        "**bold** `inline code`"
    )
    assert normalize(text).content == text


def test_fenced_code_block_unchanged_and_body_collapsed() -> None:
    assert (
        normalize("```python\nif x:\n    return 1\n```").content
        == "```python\nif x:\n    return 1\n```"
    )
    assert normalize("```\na    b\n```").content == "```\na b\n```"


def test_html_document_unchanged() -> None:
    text = '<div class="note">\n<p>Hello <b>world</b></p>\n</div>'
    assert normalize(text).content == text


def test_punctuation_document_unchanged() -> None:
    text = "Hello, world! (test) — #tag *em* _em_ `code`"
    assert normalize(text).content == text


def test_cyrillic_document_unchanged() -> None:
    text = "Привет, мир!\nЁлка — это тест."
    assert normalize(text).content == text


def test_nfc_normalization() -> None:
    result = normalize("e\u0301")
    assert result.content == "é"
    assert result.content_hash == hashlib.sha256("é".encode()).hexdigest()


def test_nbsp_preserved_and_only_nbsp_line_not_blank() -> None:
    assert normalize("a\u00a0b").content == "a\u00a0b"
    assert normalize("\u00a0").content == "\u00a0"


def test_empty_input_content_and_hash() -> None:
    result = normalize("")
    assert result.content == ""
    assert result.content_hash == EMPTY_HASH


def test_whitespace_only_crlf_input_content_and_hash() -> None:
    result = normalize(" \t\r\n\n  \t")
    assert result.content == ""
    assert result.content_hash == EMPTY_HASH


def test_trailing_whitespace_stripped_and_known_hash() -> None:
    result = normalize("abc  ")
    assert result.content == "abc"
    assert result.content_hash == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_leading_indent_preserved_and_trailing_stripped() -> None:
    result = normalize("  abc  ")
    assert result.content == "  abc"
    assert result.content_hash == hashlib.sha256(b"  abc").hexdigest()


@pytest.mark.parametrize(
    "text",
    [
        "",
        "  \t  ",
        "a\r\nb\rc\nd",
        "a    b\t\tb",
        "  - nested list item",
        "a\n\n\n\nb",
        "# Title\n\n- item\n\n> quote\n\n[link](url)\n\n**bold** `code`",
        '<div class="note">\n<p>Hello <b>world</b></p>\n</div>',
        "Привет, мир!\nЁлка — это тест.",
        "e\u0301",
        "Hello ,  world !!!",
        "line  \nnext",
    ],
)
def test_hash_invariant_and_shape(text: str) -> None:
    result = normalize(text)
    assert result.content_hash == hashlib.sha256(result.content.encode("utf-8")).hexdigest()
    assert re.fullmatch(r"[0-9a-f]{64}", result.content_hash) is not None


@pytest.mark.parametrize(
    "text",
    [
        "",
        " \t  ",
        "a\r\nb\rc\nd",
        "a    b\t\tb",
        "  - nested list item",
        "a\n\n\n\nb",
        "# Title\n\n- item\n\n> quote\n\n[link](url)\n\n**bold** `code`",
        '<div class="note">\n<p>Hello <b>world</b></p>\n</div>',
        "Привет, мир!\nЁлка — это тест.",
        "e\u0301",
    ],
)
def test_idempotence(text: str) -> None:
    once = normalize(text)
    twice = normalize(once.content)
    assert twice == once


@pytest.mark.parametrize(
    "ch", ["\x0b", "\x0c", "\x85", "\u2028", "\u2029", "\ufeff", "\u200b", "\x00"]
)
def test_non_linebreak_characters_preserved(ch: str) -> None:
    assert normalize(f"a{ch}b").content == f"a{ch}b"


def test_mixed_leading_prefix_preserved() -> None:
    assert normalize(" \t a").content == " \t a"


def test_normalize_returns_normalized_content() -> None:
    assert type(normalize("x")) is NormalizedContent


def test_collapsed_blank_run_known_vector() -> None:
    result = normalize("a\n\n\n\nb")
    assert result.content == "a\n\nb"
    assert result.content_hash == hashlib.sha256(b"a\n\nb").hexdigest()


def test_frozen_dataclass_rejects_field_assignment() -> None:
    result = normalize("abc")
    with pytest.raises(FrozenInstanceError):
        result.content = "x"


def test_trailing_whitespace_on_line_stripped() -> None:
    assert normalize("line  \nnext").content == "line\nnext"


def test_internal_run_with_punctuation_collapsed() -> None:
    assert normalize("Hello ,  world !!!").content == "Hello , world !!!"
