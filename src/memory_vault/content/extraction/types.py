"""Extraction contracts: source inputs and extraction results.

This module is deliberately dependency-free. It imports nothing from
ORM/SQLAlchemy or any heavy library, so extraction contracts can be
understood, type-checked and tested without pulling the database or network
into scope.

``ExtractionResult`` deliberately has NO status, error, version or hash
fields:

- Status is a persistence concern, recorded when extraction completes or
  fails, not carried inside the result object.
- Errors are raised as exceptions (see ``memory_vault.content.extraction.
  errors``), not embedded in results.
- Version is a class attribute of the extractor, not of the result.
- The content hash is computed by the persistence layer from
  ``result.content``; extraction never recomputes or stores it.

Extraction is strictly additive: it never mutates the source
``KnowledgeItem``. Empty extraction is reported via ``EmptyExtractionResult``
with a machine-readable ``reason`` code instead of an empty result object.
"""

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path


class ExtractorType(StrEnum):
    """Kind of source content an extractor processes."""

    TEXT = "TEXT"
    WEB_PAGE = "WEB_PAGE"
    PDF = "PDF"


class ExtractionStatus(StrEnum):
    """Outcome category of an extraction attempt (persistence concern)."""

    SUCCESS = "SUCCESS"
    EMPTY = "EMPTY"
    FAILED = "FAILED"


@dataclass(frozen=True, slots=True)
class ExtractionResult:
    """Successful extraction output.

    ``metadata`` must be JSON-serializable (``dict[str, object]``).
    """

    content: str
    title: str | None
    metadata: dict[str, object]


@dataclass(frozen=True, slots=True)
class EmptyExtractionResult:
    """Extraction produced no text; carries a machine-readable reason.

    ``metadata`` defaults to an empty dict and must also be JSON-
    serializable when populated.
    """

    reason: str
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class TextInput:
    """Source input for text extraction."""

    text: str
    title: str | None = None


@dataclass(frozen=True, slots=True)
class WebPageInput:
    """Source input for web page extraction."""

    url: str


@dataclass(frozen=True, slots=True)
class PdfInput:
    """Source input for PDF extraction from in-memory bytes."""

    data: bytes
    mime_type: str | None = None
    filename: str | None = None


@dataclass(frozen=True, slots=True)
class StoredPdfInput:
    """Source input for PDF extraction from a verified local temp file.

    ``sha256`` is informational: the caller (``ContentExtractionService``)
    verifies object size and SHA-256 while spooling the object into ``path``
    before calling ``PdfExtractor.extract``. ``PdfExtractor`` does not re-hash
    the file; it only enforces the size limit and PDF signature.
    """

    path: Path
    size_bytes: int
    sha256: str | None = None
    mime_type: str | None = None
    filename: str | None = None
