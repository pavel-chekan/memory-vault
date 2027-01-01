"""PDF page-span validation and chunk-to-page mapping."""

from collections.abc import Mapping

from memory_vault.content.chunking.errors import TerminalChunkingError
from memory_vault.content.chunking.types import PageSpan

SOURCE_METADATA_INVALID = "CHUNKING_SOURCE_METADATA_INVALID"


def _invalid(message: str) -> TerminalChunkingError:
    return TerminalChunkingError(SOURCE_METADATA_INVALID, message)


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def parse_pdf_page_spans(
    metadata: object,
    content_length: int,
) -> tuple[PageSpan, ...]:
    """Validate ``metadata['pages']`` and return parsed page spans.

    Missing, empty or malformed metadata is a terminal error.
    """
    if not isinstance(metadata, Mapping):
        raise _invalid("extraction metadata is not an object")
    raw_pages = metadata.get("pages")
    if not isinstance(raw_pages, list) or not raw_pages:
        raise _invalid("extraction metadata has no non-empty 'pages' list")
    if content_length < 0:
        raise _invalid("content length must be non-negative")

    spans: list[PageSpan] = []
    previous: PageSpan | None = None
    for item in raw_pages:
        if not isinstance(item, Mapping):
            raise _invalid("page entry is not an object")
        page_number = item.get("page_number")
        start = item.get("start")
        end = item.get("end")
        if not (_is_int(page_number) and _is_int(start) and _is_int(end)):
            raise _invalid("page entry requires integer page_number/start/end")
        assert isinstance(page_number, int)
        assert isinstance(start, int)
        assert isinstance(end, int)
        if page_number < 1:
            raise _invalid("page_number must be at least 1")
        if start < 0 or end <= start or end > content_length:
            raise _invalid("page offsets are outside the content range")
        if previous is not None:
            if start < previous.end:
                raise _invalid("page spans overlap or are unsorted")
            if page_number <= previous.page_number:
                raise _invalid("page numbers must be strictly increasing")
        span = PageSpan(page_number=page_number, start=start, end=end)
        spans.append(span)
        previous = span

    return tuple(spans)


def page_range_for_span(
    start: int,
    end: int,
    pages: tuple[PageSpan, ...],
) -> tuple[int | None, int | None, tuple[int, ...]]:
    """Return inclusive page range and exact overlapping page numbers."""
    overlapping = [p for p in pages if p.start < end and p.end > start]
    if not overlapping:
        return (None, None, ())
    page_numbers = tuple(p.page_number for p in overlapping)
    return (min(page_numbers), max(page_numbers), page_numbers)
