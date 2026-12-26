"""PDF extraction via pypdf (pure-Python, BSD-licensed).

pypdf parses PDFs synchronously and CPU-bound, so the whole parse+extract
runs in ``asyncio.to_thread`` to keep the event loop free (workers must not
block the loop; a blocked loop also blocks the lease heartbeat).

Validation order and error codes (all ``TerminalExtractionError``):

1. A single leading UTF-8 BOM is stripped; the remaining bytes must then
   start with ``%PDF-`` -> ``PDF_SIGNATURE_INVALID`` otherwise.
2. ``len(data) > MAX_PDF_BYTES`` -> ``PDF_TOO_LARGE``.
3. pypdf parse or page-structure failures -> ``CORRUPTED_PDF``. Metadata read
   failures are NOT fatal: malformed dates, non-string fields and pypdf
   errors raised while resolving ``/Info`` are treated as absent so textual
   content is still extracted. Text content always wins over metadata.
4. ``reader.is_encrypted`` with empty-password decryption failing ->
   ``ENCRYPTED_PDF``. If empty-password decryption succeeds, continue normally.
5. ``len(reader.pages) > MAX_PDF_PAGES`` -> ``PDF_PAGE_LIMIT``.
6. ``NotImplementedError`` raised by pypdf (unsupported stream filter or
   unsupported encryption handler) -> ``UNSUPPORTED_PDF``. pypdf does not
   distinguish those two cases at that boundary, so neither code claims the
   document is encrypted.

PDF exception taxonomy:

- ``LimitReachedError`` means pypdf's decompression/size/cycle guard fired.
  That is terminal and gets its own code, ``PDF_LIMIT_REACHED``.
- Any other ``PyPdfError`` is a parse/structure problem: terminal
  ``CORRUPTED_PDF``.
- ``MemoryError`` is retryable (``PDF_MEMORY``).
- Local file I/O errors while reading a stored temp file are retryable with
  the dedicated code ``PDF_IO_ERROR``.
- Genuine programming errors (e.g. ``RuntimeError``) are not disguised as
  document corruption and propagate unchanged.

Corrupted, encrypted, unsupported and oversized PDFs are TERMINAL — never
retryable, because re-attempting cannot change the source bytes.

Metadata uses ISO-8601 strings (no ``datetime`` objects) so the result stays
JSON-serializable. Page offsets are recorded so ``content[start:end]`` equals
that page's normalized text, including the ``"\\n\\n"`` separator between
pages, instead of duplicating page text in metadata.
"""

import asyncio
import datetime
import io
import os
from pathlib import Path
from typing import BinaryIO, ClassVar, TypedDict

from pypdf import PasswordType, PdfReader
from pypdf.errors import LimitReachedError, PyPdfError

from memory_vault.content import normalize
from memory_vault.content.extraction.errors import (
    RetryableExtractionError,
    TerminalExtractionError,
)
from memory_vault.content.extraction.types import (
    EmptyExtractionResult,
    ExtractionResult,
    ExtractorType,
    PdfInput,
    StoredPdfInput,
)

MAX_PDF_BYTES = 20 * 1024 * 1024
MAX_PDF_PAGES = 500

_PDF_SIGNATURE = b"%PDF-"
_BOM_PREFIX = b"\xef\xbb\xbf"


class _Extracted(TypedDict):
    """Plain values returned from the worker thread (no pypdf objects)."""

    content: str
    title: str | None
    metadata: dict[str, object]
    page_count: int
    pages: list[dict[str, int]]


class PdfExtractor:
    """Extract text from a PDF via pypdf, offloading all parse work to a thread."""

    extractor_type: ClassVar[ExtractorType] = ExtractorType.PDF
    version: ClassVar[int] = 1

    async def extract(
        self,
        source: PdfInput | StoredPdfInput,
    ) -> ExtractionResult | EmptyExtractionResult:
        """Validate, parse and extract PDF text; raise terminal errors on failure."""
        if isinstance(source, StoredPdfInput):
            extracted = await asyncio.to_thread(
                self._parse_and_extract_stored,
                source.path,
                source.size_bytes,
                source.filename,
            )
        else:
            data = source.data

            if data.startswith(_BOM_PREFIX):
                data = data[len(_BOM_PREFIX) :]

            if len(data) < len(_PDF_SIGNATURE) or not data.startswith(_PDF_SIGNATURE):
                raise TerminalExtractionError("PDF_SIGNATURE_INVALID", "missing %PDF- signature")

            if len(data) > MAX_PDF_BYTES:
                raise TerminalExtractionError("PDF_TOO_LARGE", "PDF exceeds MAX_PDF_BYTES")

            extracted = await asyncio.to_thread(self._parse_and_extract, data, source.filename)

        if not extracted["pages"]:
            return EmptyExtractionResult("NO_TEXT_LAYER", {"page_count": extracted["page_count"]})

        return ExtractionResult(
            content=extracted["content"],
            title=extracted["title"],
            metadata=extracted["metadata"],
        )

    def _parse_and_extract(self, data: bytes, filename: str | None) -> _Extracted:
        """Parse and extract in-memory bytes in a worker thread."""
        try:
            return self._extract_reader(self._open_reader(io.BytesIO(data)), filename)
        except TerminalExtractionError:
            raise
        except MemoryError as exc:
            raise RetryableExtractionError("PDF_MEMORY", str(exc)) from exc
        except LimitReachedError as exc:
            raise TerminalExtractionError("PDF_LIMIT_REACHED", str(exc)) from exc
        except (PyPdfError, ValueError, KeyError, IndexError, TypeError) as exc:
            raise TerminalExtractionError("CORRUPTED_PDF", str(exc)) from exc
        except NotImplementedError as exc:
            raise TerminalExtractionError("UNSUPPORTED_PDF", str(exc)) from exc

    def _parse_and_extract_stored(
        self,
        path: Path,
        declared_size: int,
        filename: str | None,
    ) -> _Extracted:
        """Open, validate and parse a stored file inside a worker thread.

        The file handle is opened, read and closed entirely in the worker
        thread so the event loop never performs blocking file I/O. Integrity
        (size and SHA-256) was already verified by the caller while spooling;
        this method checks the size limit and ``%PDF-`` signature only.
        """
        try:
            with path.open("rb") as handle:
                actual_size = os.fstat(handle.fileno()).st_size
                if declared_size > MAX_PDF_BYTES or actual_size > MAX_PDF_BYTES:
                    raise TerminalExtractionError("PDF_TOO_LARGE", "PDF exceeds MAX_PDF_BYTES")

                head = handle.read(len(_BOM_PREFIX) + len(_PDF_SIGNATURE))
                if head.startswith(_BOM_PREFIX):
                    head = head[len(_BOM_PREFIX) :]
                if len(head) < len(_PDF_SIGNATURE) or not head.startswith(_PDF_SIGNATURE):
                    raise TerminalExtractionError(
                        "PDF_SIGNATURE_INVALID", "missing %PDF- signature"
                    )

                handle.seek(0)
                return self._extract_reader(self._open_reader(handle), filename)
        except TerminalExtractionError:
            raise
        except MemoryError as exc:
            raise RetryableExtractionError("PDF_MEMORY", str(exc)) from exc
        except LimitReachedError as exc:
            raise TerminalExtractionError("PDF_LIMIT_REACHED", str(exc)) from exc
        except (PyPdfError, ValueError, KeyError, IndexError, TypeError) as exc:
            raise TerminalExtractionError("CORRUPTED_PDF", str(exc)) from exc
        except NotImplementedError as exc:
            raise TerminalExtractionError("UNSUPPORTED_PDF", str(exc)) from exc
        except OSError as exc:
            raise RetryableExtractionError("PDF_IO_ERROR", str(exc)) from exc

    def _extract_reader(self, reader: PdfReader, filename: str | None) -> _Extracted:
        """Extract text and metadata from an already-open reader."""
        if reader.is_encrypted and reader.decrypt("") == PasswordType.NOT_DECRYPTED:
            raise TerminalExtractionError("ENCRYPTED_PDF", "empty-password decryption failed")

        page_count = len(reader.pages)
        if page_count > MAX_PDF_PAGES:
            raise TerminalExtractionError("PDF_PAGE_LIMIT", "PDF exceeds MAX_PDF_PAGES")

        pages: list[dict[str, int]] = []
        parts: list[str] = []
        offset = 0
        for index, page in enumerate(reader.pages):
            text = normalize(page.extract_text() or "").content
            if not text:
                continue
            start = offset
            parts.append(text)
            offset = start + len(text) + len("\n\n")
            pages.append({"page_number": index + 1, "start": start, "end": start + len(text)})

        values = self._read_metadata_safely(reader)
        metadata: dict[str, object] = {"page_count": page_count, "pages": pages}
        for key, value in values.items():
            if key != "title":
                metadata[key] = value

        return {
            "content": "\n\n".join(parts),
            "title": values.get("title") or self._filename_title(filename),
            "metadata": metadata,
            "page_count": page_count,
            "pages": pages,
        }

    @staticmethod
    def _open_reader(stream: BinaryIO) -> PdfReader:
        """Construct a reader, mapping pypdf's NotImplementedError to UNSUPPORTED_PDF.

        pypdf raises ``NotImplementedError`` both for unsupported stream filters
        and for unsupported encryption handlers, and does not distinguish them
        at this boundary. Neither case proves the document is encrypted, so the
        code is ``UNSUPPORTED_PDF`` (``ENCRYPTED_PDF`` stays reserved for a
        failed empty-password decryption).
        """
        try:
            return PdfReader(stream)
        except NotImplementedError as exc:
            raise TerminalExtractionError("UNSUPPORTED_PDF", str(exc)) from exc

    def _read_metadata_safely(self, reader: PdfReader) -> dict[str, str]:
        """Read metadata, treating any metadata failure as absent.

        ``reader.metadata`` (``DocumentInformation``) may raise ``PyPdfError``
        when the trailer ``/Info`` is not a dictionary or an indirect object
        fails to resolve. Metadata is optional, so such failures must never
        abort extraction and discard successfully extracted text.
        """
        try:
            return self._read_metadata(reader)
        except PyPdfError, ValueError, TypeError, AttributeError, KeyError:
            return {}

    def _read_metadata(self, reader: PdfReader) -> dict[str, str]:
        """Return present metadata fields; dates as ISO-8601 strings."""
        info = reader.metadata
        if info is None:
            return {}
        values: dict[str, str] = {}
        for key, value in (
            ("title", info.title),
            ("author", info.author),
            ("subject", info.subject),
            ("producer", info.producer),
            ("creator", info.creator),
        ):
            if isinstance(value, str) and value:
                values[key] = value.strip()
        for date_key in ("creation_date", "modification_date"):
            try:
                date_value = getattr(info, date_key)
            except PyPdfError, ValueError:
                # A single unparsable date must not discard the other fields.
                continue
            if isinstance(date_value, datetime.datetime):
                values[date_key] = date_value.isoformat()
        return values

    @staticmethod
    def _filename_title(filename: str | None) -> str | None:
        """Fall back to the trimmed filename when PDF metadata has no title."""
        if filename:
            trimmed = filename.strip()
            return trimmed or None
        return None
