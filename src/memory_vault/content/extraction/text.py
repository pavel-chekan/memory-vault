"""Plain-text extraction: normalize text and report links as metadata.

``TextExtractor`` implements ``ContentExtractor[TextInput]``. The only
"technical noise" it removes is one leading UTF-8 BOM (``"\\ufeff"``) and all
NUL characters (``"\\x00"``). Everything else is delegated to
``memory_vault.content.normalizer.normalize``, the single source of truth for
whitespace and line-ending handling.

Deliberately NOT done here:

- No Markdown-to-HTML (or HTML-to-Markdown) conversion: markers such as ``#``,
  ``*`` or ``[]()`` are content and are preserved verbatim.
- No case folding: ``normalize`` never changes case and neither does this
  extractor.
- No stripping of Markdown, HTML, punctuation or links.

Links found in the normalized content are reported in ``metadata["links"]``
instead of being inlined, rewritten or removed from ``content``. Extraction is
strictly additive: the stored text must stay identical to the normalized
source, and consumers that need URLs (fetching, deduplication) read the
metadata. Metadata remains JSON-serializable (``dict[str, object]``) so it can
be persisted without custom encoders.

The extractor is pure and stateless: no I/O, no database, no network.
"""

import re
from typing import ClassVar

from memory_vault.content.extraction.errors import TerminalExtractionError
from memory_vault.content.extraction.types import (
    EmptyExtractionResult,
    ExtractionResult,
    ExtractorType,
    TextInput,
)
from memory_vault.content.normalizer import normalize

MAX_LINKS = 100

_BOM = "\ufeff"
_NUL = "\x00"

# Conservative URL candidate: an explicit http(s) scheme (case-insensitive)
# followed by at least one non-space character. ``<``, ``>`` and ``"`` terminate
# a candidate because they are markup/quote delimiters, never part of a URL in
# prose. Matching case-insensitively never rewrites the emitted URL.
_URL_RE = re.compile(r"https?://[^\s<>\"]+", re.IGNORECASE)
_HOST_END_RE = re.compile(r"[/?#]")

# Characters that cannot end a URL. ``)`` and ``]`` are handled separately (see
# ``_strip_trailing_punctuation``) because closing brackets may be balanced.
_TRAILING_PUNCTUATION = frozenset(".,;:!?}\"'\u00bb")


def _strip_trailing_punctuation(url: str) -> str:
    """Trim sentence punctuation from the end of a URL candidate.

    A trailing ``)`` or ``]`` is removed only while it is unbalanced, i.e. while
    the candidate contains more closers than openers of that bracket type. This
    keeps the closing bracket of a balanced pair such as ``.../Foo_(bar)`` or
    ``http://[::1]:8080`` while stripping the sentence punctuation of
    ``(see https://example.com/x)`` and ``see https://example.com/x]``. Other
    punctuation is stripped unconditionally and the loop repeats so combinations
    such as ``https://example.com/x.)`` are fully cleaned.

    Bracket counts are computed once and maintained while trimming, and the
    trim boundary is tracked as an index, so the function is O(n) even for a
    pathological candidate with thousands of trailing brackets. Only closers
    can be removed, so the opener counts never change.
    """
    end = len(url)
    open_paren = url.count("(")
    close_paren = url.count(")")
    open_bracket = url.count("[")
    close_bracket = url.count("]")
    while end:
        last = url[end - 1]
        if last == ")" and close_paren > open_paren:
            close_paren -= 1
        elif last == "]" and close_bracket > open_bracket:
            close_bracket -= 1
        elif last not in _TRAILING_PUNCTUATION:
            break
        end -= 1
    return url[:end]


def _looks_like_url(url: str) -> bool:
    """Require a host part containing at least one alphanumeric character.

    This rejects bare schemes and punctuation-only hosts (``https://.``) while
    accepting hosts such as ``example.com``, ``localhost:8000`` and
    ``[::1]:8080``. Balanced trailing brackets survive
    ``_strip_trailing_punctuation``, so IPv6 hosts are not truncated.
    """
    _, _, remainder = url.partition("://")
    host = _HOST_END_RE.split(remainder, maxsplit=1)[0]
    return any(character.isalnum() for character in host)


def _extract_links(content: str) -> list[str]:
    """Return absolute http(s) URLs in first-appearance order, deduplicated."""
    links: list[str] = []
    seen: set[str] = set()
    for match in _URL_RE.finditer(content):
        url = _strip_trailing_punctuation(match.group(0))
        if not _looks_like_url(url) or url in seen:
            continue
        seen.add(url)
        links.append(url)
        if len(links) == MAX_LINKS:
            break
    return links


class TextExtractor:
    """Normalize plain text and report absolute links as metadata."""

    extractor_type: ClassVar[ExtractorType] = ExtractorType.TEXT
    version: ClassVar[int] = 1

    async def extract(self, source: TextInput) -> ExtractionResult | EmptyExtractionResult:
        """Strip one leading BOM and all NULs, normalize, then collect links."""
        text = source.text
        if text.startswith(_BOM):
            text = text[len(_BOM) :]
        text = text.replace(_NUL, "")

        try:
            normalized = normalize(text)
        except UnicodeEncodeError as exc:
            raise TerminalExtractionError("INVALID_TEXT_ENCODING", str(exc)) from exc

        if not normalized.content:
            return EmptyExtractionResult(reason="EMPTY_TEXT")

        metadata: dict[str, object] = {"links": _extract_links(normalized.content)}
        return ExtractionResult(
            content=normalized.content,
            title=source.title,
            metadata=metadata,
        )
