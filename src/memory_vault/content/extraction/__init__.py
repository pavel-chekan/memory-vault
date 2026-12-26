"""Text-extraction package: contracts, errors, protocol and plain-text extractor.

This ``__init__`` is intentionally light. It re-exports the dependency-free
contracts, the error hierarchy, the ``ContentExtractor`` protocol and
``TextExtractor`` only.

It must never import ``memory_vault.content.extraction.pdf``, ``pypdf``,
``httpx``, the ORM or SQLAlchemy: text-only deployments must be able to
``import memory_vault.content.extraction`` without loading PDF parsing
dependencies. Import ``memory_vault.content.extraction.pdf`` explicitly where
PDF support is actually needed.
"""

from memory_vault.content.extraction.errors import (
    ExtractionError,
    RetryableExtractionError,
    TerminalExtractionError,
)
from memory_vault.content.extraction.protocol import ContentExtractor
from memory_vault.content.extraction.text import TextExtractor
from memory_vault.content.extraction.types import (
    EmptyExtractionResult,
    ExtractionResult,
    ExtractionStatus,
    ExtractorType,
    PdfInput,
    StoredPdfInput,
    TextInput,
    WebPageInput,
)

__all__ = [
    "ContentExtractor",
    "EmptyExtractionResult",
    "ExtractionError",
    "ExtractionResult",
    "ExtractionStatus",
    "ExtractorType",
    "PdfInput",
    "RetryableExtractionError",
    "StoredPdfInput",
    "TerminalExtractionError",
    "TextExtractor",
    "TextInput",
    "WebPageInput",
]
