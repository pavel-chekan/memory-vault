import re

import pytest

from memory_vault.content.chunking import (
    Chunk,
    ChunkingConfig,
    Heading,
    PageSpan,
    RecursiveChunkingStrategy,
    TerminalChunkingError,
    WhitespaceTokenizer,
    page_range_for_span,
    parse_pdf_page_spans,
)
from memory_vault.content.chunking.tokenizer import Tokenizer
from memory_vault.content.chunking.types import TokenSpan


def _strategy(
    *,
    target: int = 400,
    max_tokens: int = 600,
    overlap: int = 0,
    tokenizer: Tokenizer | None = None,
) -> RecursiveChunkingStrategy:
    return RecursiveChunkingStrategy(
        config=ChunkingConfig(
            target_tokens=target,
            max_tokens=max_tokens,
            overlap_tokens=overlap,
        ),
        tokenizer=tokenizer,
    )


def _assert_invariants(
    text: str,
    chunks: tuple[Chunk, ...],
    *,
    tokenizer: Tokenizer | None = None,
) -> None:
    tokenizer = tokenizer or WhitespaceTokenizer()
    for chunk in chunks:
        assert 0 <= chunk.start_char < chunk.end_char <= len(text)
        assert chunk.content != ""
        assert chunk.content == text[chunk.start_char : chunk.end_char]
        assert chunk.token_count == tokenizer.count(chunk.content)
        assert text.find(chunk.content, chunk.start_char) == chunk.start_char


def test_empty_text_returns_no_chunks() -> None:
    assert _strategy().chunk("") == ()


@pytest.mark.parametrize("text", ["   ", "\t", "\u00a0\u00a0"])
def test_non_empty_tokenless_text_yields_one_zero_token_chunk(text: str) -> None:
    chunks = _strategy().chunk(text)

    assert len(chunks) == 1
    assert chunks[0].content == text
    assert chunks[0].token_count == 0
    assert chunks[0].start_char == 0
    assert chunks[0].end_char == len(text)


def test_newline_only_text_falls_back_to_single_chunk() -> None:
    text = "\n\n"

    chunks = _strategy().chunk(text)

    assert len(chunks) == 1
    assert chunks[0].content == text
    assert chunks[0].token_count == 0
    _assert_invariants(text, chunks)


def test_single_character_text() -> None:
    chunks = _strategy().chunk("x")

    assert len(chunks) == 1
    assert chunks[0].content == "x"
    _assert_invariants("x", chunks)


def test_deterministic_output() -> None:
    text = "# Title\n\none two three\n\n## Sub\n\nfour five six seven"
    strategy = _strategy(target=2, max_tokens=3, overlap=1)

    first = strategy.chunk(text)
    second = strategy.chunk(text)

    assert first == second
    _assert_invariants(text, first)


def test_preserves_paragraph_boundaries_when_paragraphs_fit() -> None:
    text = "one two\n\nthree four five six"
    chunks = _strategy(target=4, max_tokens=5).chunk(text)

    assert [chunk.content for chunk in chunks] == ["one two", "three four five six"]
    assert chunks[0].end_char < chunks[1].start_char
    _assert_invariants(text, chunks)


def test_paragraph_leaf_can_exceed_target_but_not_max() -> None:
    text = "one two three four five"
    chunks = _strategy(target=2, max_tokens=5).chunk(text)

    assert len(chunks) == 1
    assert chunks[0].token_count == 5
    assert chunks[0].token_count <= 5


def test_recursive_line_split_without_character_splitting() -> None:
    text = "one two\nthree four five"
    chunks = _strategy(target=2, max_tokens=3).chunk(text)

    assert [chunk.content for chunk in chunks] == ["one two", "three four five"]
    _assert_invariants(text, chunks)


def test_recursive_token_split_on_single_line() -> None:
    text = "one two three four"
    chunks = _strategy(target=2, max_tokens=2).chunk(text)

    assert [chunk.content for chunk in chunks] == ["one two", "three four"]
    _assert_invariants(text, chunks)


def test_overlap_uses_token_boundaries_and_may_exceed_target_not_max() -> None:
    text = "a b\n\nc d"
    chunks = _strategy(target=3, max_tokens=5, overlap=2).chunk(text)

    assert len(chunks) == 2
    assert chunks[0].content == "a b"
    assert chunks[1].content == "a b\n\nc d"
    assert chunks[1].token_count == 4
    assert chunks[1].token_count > 3
    assert chunks[1].token_count <= 5
    assert chunks[1].start_char == 0
    assert chunks[1].start_char < chunks[0].end_char
    _assert_invariants(text, chunks)


def test_overlap_drops_earliest_tokens_to_stay_under_max() -> None:
    text = "a b\n\nc d e"
    chunks = _strategy(target=3, max_tokens=4, overlap=2).chunk(text)

    assert len(chunks) == 2
    assert chunks[0].content == "a b"
    assert chunks[1].content == "b\n\nc d e"
    assert chunks[1].token_count == 4
    assert chunks[1].start_char == text.index("b")
    _assert_invariants(text, chunks)


def test_zero_overlap_never_duplicates_content() -> None:
    text = "one two\n\nthree four"
    chunks = _strategy(target=2, max_tokens=3, overlap=0).chunk(text)

    assert len(chunks) == 2
    assert chunks[0].end_char <= chunks[1].start_char


def test_heading_detection_requires_atx_column_zero_and_space() -> None:
    text = "# Title\n\n##Sub\n\n # Indented\n\n####### Seven\n\n###\tTab heading"
    chunks = _strategy(target=100, max_tokens=100).chunk(text)

    assert chunks[0].heading_path == (Heading(1, "Title"),)
    assert all(heading.text != "Sub" for chunk in chunks for heading in chunk.heading_path)
    assert all(heading.text != "Indented" for chunk in chunks for heading in chunk.heading_path)
    assert all(heading.text != "Seven" for chunk in chunks for heading in chunk.heading_path)
    assert any(
        heading.text == "Tab heading" and heading.level == 3
        for chunk in chunks
        for heading in chunk.heading_path
    )
    _assert_invariants(text, chunks)


def test_heading_path_stack_and_heading_forces_new_chunk() -> None:
    text = (
        "# Title\n\nintro\n\n## Sub\n\nbody\n\n### Deep\n\nmore\n\n## Back\n\ntail\n\n# Next\n\nend"
    )
    chunks = _strategy(target=50, max_tokens=50).chunk(text)

    content_to_path = {chunk.content: chunk.heading_path for chunk in chunks}
    assert content_to_path["# Title\n\nintro"] == (Heading(1, "Title"),)
    assert content_to_path["## Sub\n\nbody"] == (
        Heading(1, "Title"),
        Heading(2, "Sub"),
    )
    assert content_to_path["### Deep\n\nmore"] == (
        Heading(1, "Title"),
        Heading(2, "Sub"),
        Heading(3, "Deep"),
    )
    assert content_to_path["## Back\n\ntail"] == (
        Heading(1, "Title"),
        Heading(2, "Back"),
    )
    assert content_to_path["# Next\n\nend"] == (Heading(1, "Next"),)
    for chunk in chunks:
        if chunk.content.startswith("#"):
            assert (
                chunk.heading_path[-1].text == chunk.content.split("\n", 1)[0].lstrip("# ").strip()
            )
    _assert_invariants(text, chunks)


def test_heading_forces_finalize_even_when_current_chunk_has_room() -> None:
    text = "intro\n\n## Heading\n\nbody"
    chunks = _strategy(target=100, max_tokens=100, overlap=2).chunk(text)

    assert [chunk.content for chunk in chunks] == ["intro", "## Heading\n\nbody"]
    assert chunks[1].start_char == text.index("## Heading")
    assert chunks[1].heading_path == (Heading(2, "Heading"),)


def test_heading_boundary_excluded_from_overlap() -> None:
    text = "# H\n\none two\n\nthree four"
    chunks = _strategy(target=4, max_tokens=5, overlap=2).chunk(text)

    assert len(chunks) == 2
    assert chunks[0].content == "# H\n\none two"
    assert chunks[1].content == "one two\n\nthree four"
    assert "#" not in chunks[1].content
    assert chunks[1].start_char >= chunks[0].start_char + len("# H")
    assert chunks[1].heading_path == (Heading(1, "H"),)


def test_heading_only_prevents_overlap_of_heading_line() -> None:
    text = "# H\n\none two three"
    chunks = _strategy(target=3, max_tokens=3, overlap=2).chunk(text)

    assert chunks[0].content == "# H"
    assert chunks[1].content == "one two three"
    assert chunks[1].start_char == text.index("one")
    _assert_invariants(text, chunks)


class _CharTokenizer:
    name = "chars"
    version = 1
    _re = re.compile(r"\S+")

    def token_spans(self, text: str) -> tuple[TokenSpan, ...]:
        return tuple(TokenSpan(match.start(), match.end()) for match in self._re.finditer(text))

    def count(self, text: str) -> int:
        return sum(len(match.group(0)) for match in self._re.finditer(text))


def test_oversized_single_token_is_emitted_alone_even_over_max() -> None:
    tokenizer = _CharTokenizer()
    text = "abcdef\n\nx y"
    chunks = _strategy(
        target=2,
        max_tokens=2,
        overlap=1,
        tokenizer=tokenizer,
    ).chunk(text)

    assert chunks[0].content == "abcdef"
    assert chunks[0].token_count == 6
    assert chunks[1].content == "x y"
    assert chunks[1].start_char == text.index("x")
    assert chunks[1].token_count == 2
    _assert_invariants(text, chunks, tokenizer=tokenizer)


def test_oversized_single_token_not_used_for_overlap() -> None:
    tokenizer = _CharTokenizer()
    text = "abcdef\n\ngh"
    chunks = _strategy(
        target=3,
        max_tokens=3,
        overlap=2,
        tokenizer=tokenizer,
    ).chunk(text)

    assert chunks[0].content == "abcdef"
    assert chunks[1].content == "gh"
    assert chunks[1].start_char == text.index("gh")
    _assert_invariants(text, chunks, tokenizer=tokenizer)


def test_hard_cap_never_exceeded_for_normal_chunks() -> None:
    text = "\n\n".join(f"paragraph {i} " + " ".join(f"w{j}" for j in range(7)) for i in range(6))
    chunks = _strategy(target=4, max_tokens=6, overlap=2).chunk(text)

    assert chunks
    for chunk in chunks:
        assert chunk.token_count <= 6
    _assert_invariants(text, chunks)


def test_repeated_and_degenerate_inputs_do_not_loop_or_crash() -> None:
    strategy = _strategy(target=2, max_tokens=2, overlap=1)
    for text in ["\n", " \n ", "a\n\n\n\nb", "a" * 500, "   \n\n   "]:
        chunks = strategy.chunk(text)
        if text:
            assert chunks
        _assert_invariants(text, chunks)


def test_parse_pdf_page_spans_valid_with_skipped_page_numbers() -> None:
    metadata = {
        "pages": [
            {"page_number": 1, "start": 0, "end": 5},
            {"page_number": 3, "start": 10, "end": 15},
        ]
    }

    spans = parse_pdf_page_spans(metadata, content_length=20)

    assert spans == (PageSpan(1, 0, 5), PageSpan(3, 10, 15))


@pytest.mark.parametrize(
    "metadata",
    [
        None,
        [],
        {},
        {"pages": []},
        {"pages": "nope"},
        {"pages": [None]},
        {"pages": [{"page_number": True, "start": 0, "end": 1}]},
        {"pages": [{"page_number": 0, "start": 0, "end": 1}]},
        {"pages": [{"page_number": 1, "start": True, "end": 1}]},
        {"pages": [{"page_number": 1, "start": -1, "end": 1}]},
        {"pages": [{"page_number": 1, "start": 1, "end": 1}]},
        {"pages": [{"page_number": 1, "start": 0, "end": 21}]},
        {
            "pages": [
                {"page_number": 2, "start": 0, "end": 5},
                {"page_number": 1, "start": 6, "end": 9},
            ]
        },
        {
            "pages": [
                {"page_number": 1, "start": 0, "end": 5},
                {"page_number": 2, "start": 4, "end": 9},
            ]
        },
        {
            "pages": [
                {"page_number": 2, "start": 0, "end": 5},
                {"page_number": 2, "start": 5, "end": 9},
            ]
        },
    ],
)
def test_parse_pdf_page_spans_rejects_invalid_metadata(metadata: object) -> None:
    with pytest.raises(TerminalChunkingError) as exc_info:
        parse_pdf_page_spans(metadata, content_length=20)

    assert exc_info.value.code == "CHUNKING_SOURCE_METADATA_INVALID"


def test_page_range_for_span_maps_overlaps_gaps_and_boundaries() -> None:
    pages = (PageSpan(1, 0, 5), PageSpan(3, 10, 15))

    assert page_range_for_span(0, 5, pages) == (1, 1, (1,))
    assert page_range_for_span(2, 12, pages) == (1, 3, (1, 3))
    assert page_range_for_span(5, 10, pages) == (None, None, ())
    assert page_range_for_span(5, 11, pages) == (3, 3, (3,))
    assert page_range_for_span(14, 15, pages) == (3, 3, (3,))
    assert page_range_for_span(15, 16, pages) == (None, None, ())


def test_strategy_assigns_page_mapping_from_page_spans() -> None:
    text = "alpha beta\n\ngamma delta"
    pages = (PageSpan(1, 0, 10), PageSpan(2, 12, 23))
    chunks = RecursiveChunkingStrategy(
        config=ChunkingConfig(target_tokens=2, max_tokens=3, overlap_tokens=0)
    ).chunk(text, page_spans=pages)

    assert chunks[0].page_start == 1
    assert chunks[0].page_end == 1
    assert chunks[0].page_numbers == (1,)
    assert chunks[-1].page_start == 2
    assert chunks[-1].page_end == 2
    assert chunks[-1].page_numbers == (2,)
