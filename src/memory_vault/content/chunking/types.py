"""Dependency-free chunking contracts and value objects."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PageSpan:
    """A 1-based PDF page mapped to 0-based half-open content offsets."""

    page_number: int
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class Heading:
    level: int
    text: str


@dataclass(frozen=True, slots=True)
class TokenSpan:
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class Chunk:
    content: str
    start_char: int
    end_char: int
    token_count: int
    heading_path: tuple[Heading, ...] = ()
    page_start: int | None = None
    page_end: int | None = None
    page_numbers: tuple[int, ...] = ()
