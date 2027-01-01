"""Recursive boundary-preserving chunking strategy."""

import re
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from memory_vault.content.chunking.pages import page_range_for_span
from memory_vault.content.chunking.spec import ChunkingConfig
from memory_vault.content.chunking.tokenizer import Tokenizer, WhitespaceTokenizer
from memory_vault.content.chunking.types import (
    Chunk,
    Heading,
    PageSpan,
    TokenSpan,
)

_HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(\S.*)$")
_PARAGRAPH_SEPARATOR_RE = re.compile(r"\n{2,}")


@runtime_checkable
class ChunkingStrategy(Protocol):
    name: str
    version: int

    def chunk(
        self,
        text: str,
        *,
        page_spans: tuple[PageSpan, ...] = (),
    ) -> tuple[Chunk, ...]: ...


@dataclass(frozen=True, slots=True)
class _Unit:
    start: int
    end: int
    token_count: int
    is_heading: bool = False
    heading_level: int | None = None
    heading_text: str | None = None
    heading_line_end: int | None = None
    oversized_single: bool = False


@dataclass(frozen=True, slots=True)
class _Finalized:
    chunk: Chunk
    last_heading_end: int | None
    oversized_single: bool


class RecursiveChunkingStrategy:
    """Split text on paragraphs, lines and tokens with bounded packing.

    ``name``/``version`` identify the strategy; ``config`` bounds tokens and
    ``tokenizer`` supplies token counts/spans. Output is deterministic.
    """

    def __init__(
        self,
        name: str = "recursive",
        version: int = 1,
        config: ChunkingConfig | None = None,
        tokenizer: Tokenizer | None = None,
    ) -> None:
        self.name = name
        self.version = version
        self.config = config if config is not None else ChunkingConfig()
        self.tokenizer = tokenizer if tokenizer is not None else WhitespaceTokenizer()

    def chunk(
        self,
        text: str,
        *,
        page_spans: tuple[PageSpan, ...] = (),
    ) -> tuple[Chunk, ...]:
        if text == "":
            return ()
        units = self._build_units(text)
        if not units:
            return (self._whole_text_chunk(text, page_spans),)
        return self._pack(text, units, page_spans)

    # --- expansion onto recursive units ---------------------------------

    def _build_units(self, text: str) -> list[_Unit]:
        units: list[_Unit] = []
        cursor = 0
        for match in _PARAGRAPH_SEPARATOR_RE.finditer(text):
            if match.start() > cursor:
                units.extend(self._paragraph_units(text, cursor, match.start()))
            cursor = match.end()
        if cursor < len(text):
            units.extend(self._paragraph_units(text, cursor, len(text)))
        return units

    def _paragraph_units(self, text: str, start: int, end: int) -> list[_Unit]:
        paragraph = text[start:end]
        token_count = self.tokenizer.count(paragraph)
        heading_match = self._heading_match(paragraph)
        is_heading = heading_match is not None
        heading_level = len(heading_match.group(1)) if heading_match else None
        heading_text = heading_match.group(2) if heading_match else None

        if token_count <= self.config.max_tokens:
            return [
                _Unit(
                    start=start,
                    end=end,
                    token_count=token_count,
                    is_heading=is_heading,
                    heading_level=heading_level,
                    heading_text=heading_text,
                    heading_line_end=end if is_heading else None,
                )
            ]

        line_units: list[_Unit] = []
        line_start = start
        index = 0
        for match in re.finditer("\n", paragraph):
            line_end = start + match.start()
            if line_end > line_start:
                line_units.extend(
                    self._line_units(
                        text,
                        line_start,
                        line_end,
                        is_heading=is_heading and index == 0,
                        heading_level=heading_level,
                        heading_text=heading_text,
                        heading_line_end=end if is_heading else None,
                    )
                )
                index += 1
            line_start = start + match.end()
        if line_start < end:
            line_units.extend(
                self._line_units(
                    text,
                    line_start,
                    end,
                    is_heading=is_heading and index == 0,
                    heading_level=heading_level,
                    heading_text=heading_text,
                    heading_line_end=end if is_heading else None,
                )
            )
        return line_units

    def _line_units(
        self,
        text: str,
        start: int,
        end: int,
        *,
        is_heading: bool,
        heading_level: int | None,
        heading_text: str | None,
        heading_line_end: int | None,
    ) -> list[_Unit]:
        line = text[start:end]
        count = self.tokenizer.count(line)
        if count <= self.config.max_tokens:
            return [
                _Unit(
                    start=start,
                    end=end,
                    token_count=count,
                    is_heading=is_heading,
                    heading_level=heading_level,
                    heading_text=heading_text,
                    heading_line_end=heading_line_end if is_heading else None,
                )
            ]

        token_units: list[_Unit] = []
        for span in self.tokenizer.token_spans(line):
            token_start = start + span.start
            token_end = start + span.end
            token_text = text[token_start:token_end]
            token_count = self.tokenizer.count(token_text)
            first = not token_units
            token_units.append(
                _Unit(
                    start=token_start,
                    end=token_end,
                    token_count=token_count,
                    is_heading=is_heading and first,
                    heading_level=heading_level if is_heading and first else None,
                    heading_text=heading_text if is_heading and first else None,
                    heading_line_end=(heading_line_end if is_heading and first else None),
                    oversized_single=token_count > self.config.max_tokens,
                )
            )
        if not token_units:
            # Defensive fallback for an inconsistent tokenizer count.
            return [
                _Unit(
                    start=start,
                    end=end,
                    token_count=count,
                    is_heading=is_heading,
                    heading_level=heading_level,
                    heading_text=heading_text,
                    heading_line_end=heading_line_end if is_heading else None,
                    oversized_single=True,
                )
            ]
        return token_units

    def _heading_match(self, paragraph: str) -> re.Match[str] | None:
        if "\n" in paragraph:
            return None
        return _HEADING_RE.fullmatch(paragraph)

    def _whole_text_chunk(
        self,
        text: str,
        page_spans: tuple[PageSpan, ...],
    ) -> Chunk:
        start = 0
        end = len(text)
        page_start, page_end, page_numbers = page_range_for_span(start, end, page_spans)
        return Chunk(
            content=text,
            start_char=start,
            end_char=end,
            token_count=self.tokenizer.count(text),
            heading_path=(),
            page_start=page_start,
            page_end=page_end,
            page_numbers=page_numbers,
        )

    # --- packing --------------------------------------------------------

    def _pack(
        self,
        text: str,
        units: list[_Unit],
        page_spans: tuple[PageSpan, ...],
    ) -> tuple[Chunk, ...]:
        chunks: list[Chunk] = []
        heading_stack: list[Heading] = []

        cur_start: int | None = None
        cur_end: int | None = None
        cur_has_units = False
        cur_heading_path: tuple[Heading, ...] = ()
        cur_last_heading_end: int | None = None
        cur_oversized_single = False
        last_finalized: _Finalized | None = None

        def update_heading_stack(unit: _Unit) -> None:
            if not unit.is_heading or unit.heading_level is None:
                return
            while heading_stack and heading_stack[-1].level >= unit.heading_level:
                heading_stack.pop()
            heading_stack.append(Heading(level=unit.heading_level, text=unit.heading_text or ""))

        def reset_current() -> None:
            nonlocal cur_start, cur_end, cur_has_units
            nonlocal cur_heading_path, cur_last_heading_end, cur_oversized_single
            cur_start = None
            cur_end = None
            cur_has_units = False
            cur_heading_path = ()
            cur_last_heading_end = None
            cur_oversized_single = False

        def append_unit(unit: _Unit) -> None:
            nonlocal cur_end, cur_has_units, cur_last_heading_end
            cur_end = unit.end
            cur_has_units = True
            if unit.is_heading:
                cur_last_heading_end = unit.heading_line_end or unit.end

        def finalize_current() -> None:
            nonlocal last_finalized
            if not cur_has_units or cur_start is None or cur_end is None:
                reset_current()
                return
            start = cur_start
            end = cur_end
            content = text[start:end]
            token_count = self.tokenizer.count(content)
            page_start, page_end, page_numbers = page_range_for_span(start, end, page_spans)
            chunk = Chunk(
                content=content,
                start_char=start,
                end_char=end,
                token_count=token_count,
                heading_path=cur_heading_path,
                page_start=page_start,
                page_end=page_end,
                page_numbers=page_numbers,
            )
            chunks.append(chunk)
            last_finalized = _Finalized(
                chunk=chunk,
                last_heading_end=cur_last_heading_end,
                oversized_single=cur_oversized_single,
            )
            reset_current()

        for unit in units:
            if unit.oversized_single:
                if cur_has_units:
                    finalize_current()
                if unit.is_heading:
                    update_heading_stack(unit)
                cur_start = unit.start
                cur_heading_path = tuple(heading_stack)
                cur_oversized_single = True
                append_unit(unit)
                finalize_current()
                continue

            if unit.is_heading:
                if cur_has_units:
                    finalize_current()
                update_heading_stack(unit)
                cur_start = unit.start
                cur_heading_path = tuple(heading_stack)
                append_unit(unit)
                continue

            if not cur_has_units:
                if cur_start is None:
                    cur_start = unit.start
                    cur_heading_path = tuple(heading_stack)
                append_unit(unit)
                continue

            assert cur_start is not None
            candidate_tokens = self.tokenizer.count(text[cur_start : unit.end])
            if candidate_tokens <= self.config.target_tokens:
                append_unit(unit)
                continue

            finalize_current()
            previous = last_finalized
            new_start = unit.start
            if (
                previous is not None
                and not previous.oversized_single
                and self.config.overlap_tokens > 0
            ):
                new_start = self._overlap_start(previous, unit, text)
            cur_start = new_start
            cur_heading_path = tuple(heading_stack)
            append_unit(unit)

        finalize_current()
        return tuple(chunks)

    def _overlap_start(
        self,
        previous: _Finalized,
        unit: _Unit,
        text: str,
    ) -> int:
        chunk = previous.chunk
        spans = self.tokenizer.token_spans(chunk.content)
        if not spans:
            return unit.start
        trailing: tuple[TokenSpan, ...] = spans[-self.config.overlap_tokens :]
        candidates = [chunk.start_char + span.start for span in trailing]
        if previous.last_heading_end is not None:
            candidates = [start for start in candidates if start >= previous.last_heading_end]
        for candidate in candidates:
            if candidate >= unit.end:
                continue
            if self.tokenizer.count(text[candidate : unit.end]) <= self.config.max_tokens:
                return candidate
        return unit.start
