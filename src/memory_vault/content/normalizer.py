"""Text normalization utilities.

The :func:`normalize` pipeline normalizes arbitrary text and returns the
normalized content together with its lowercase SHA-256 hex digest.

Pipeline order:

1. NFC normalization (``unicodedata.normalize("NFC", text)``)
2. ``"\\r\\n"`` -> ``"\\n"``, then ``"\\r"`` -> ``"\\n"``
3. Split strictly on ``"\\n"`` (never ``str.splitlines()``)
4. Per line: blank lines (only ASCII spaces/tabs) become ``""``; the exact
   leading ``[ \\t]*`` prefix is preserved; trailing ``[ \\t]+`` is stripped;
   runs of ``[ \\t]+`` in the body collapse to a single ASCII space
5. Join with ``"\\n"``
6. Collapse runs of three or more newlines to ``"\\n\\n"``
7. Strip leading/trailing newlines (``content.strip("\\n")``)
8. ``content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()``
9. Return ``NormalizedContent(content=content, content_hash=content_hash)``

Leading indentation (ASCII spaces and tabs) is preserved exactly; body
whitespace runs are collapsed. NFC is applied so bytes can change (e.g.
decomposed sequences become composed). Empty input, or input consisting
only of ASCII spaces, tabs and newlines, yields ``content=""`` with the
empty-string SHA-256 digest
(``e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855``) and
does not raise. The hash is invariant: it is computed over the final
normalized content, lowercase hex, 64 chars, and ``normalize`` is
idempotent: ``normalize(normalize(x).content) == normalize(x)``.

Limitations:

- Code-block and ``<pre>`` alignment collapse: internal runs of spaces/tabs
  collapse to a single space, which can damage alignment inside code blocks.
- Markdown two-trailing-space hard break removal: trailing spaces are
  stripped, so the two-space line-break convention is removed.
- NFC byte change: ``unicodedata.normalize("NFC", ...)`` changes the bytes,
  and the hash is computed over the normalized form, not the original text.
- NBSP handling: ``\\u00a0`` is preserved; a line of only NBSP characters is
  NOT blank. ``\\v``, ``\\f``, ``\\u2028``, ``\\u2029`` and ``\\x85`` are not
  line breaks and are not removed.
- Unpaired surrogate code points raise ``UnicodeEncodeError`` when the
  digest is computed, because the hash is taken over UTF-8 bytes.
"""

import hashlib
import re
import unicodedata
from dataclasses import dataclass

_TRAILING_RE = re.compile(r"[ \t]+$")
_BODY_WHITESPACE_RE = re.compile(r"[ \t]+")
_BLANK_LINE_RE = re.compile(r"[ \t]*")
_BLANK_RUN_RE = re.compile(r"\n{3,}")


@dataclass(frozen=True, slots=True)
class NormalizedContent:
    content: str
    content_hash: str


def _normalize_line(line: str) -> str:
    if _BLANK_LINE_RE.fullmatch(line):
        return ""
    body = line.lstrip(" \t")
    leading = line[: len(line) - len(body)]
    body = _TRAILING_RE.sub("", body)
    body = _BODY_WHITESPACE_RE.sub(" ", body)
    return leading + body


def _sha256_hex(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def normalize(text: str) -> NormalizedContent:
    """Normalize text and return content plus its lowercase SHA-256 hex digest."""
    normalized = unicodedata.normalize("NFC", text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")
    content = "\n".join(_normalize_line(line) for line in lines)
    content = _BLANK_RUN_RE.sub("\n\n", content)
    content = content.strip("\n")
    return NormalizedContent(content=content, content_hash=_sha256_hex(content))
