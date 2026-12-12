"""Unit tests for memory_vault.content.extraction.pdf.PdfExtractor.

These tests are pure: no database, no network and no I/O. PDFs are generated
in memory from raw bytes, so no binary fixtures are committed. The builder
below writes an uncompressed content stream with a standard Type1 font and
correct xref offsets, which keeps fixtures small while giving pypdf a genuine
text layer to parse.
"""

import asyncio
import datetime
import io
import json
from collections.abc import Callable

import pytest
from pypdf import PageObject, PdfReader, PdfWriter
from pypdf.errors import LimitReachedError, ParseError, PdfReadError

import memory_vault.content.extraction.pdf as pdf_module
from memory_vault.content.extraction import (
    EmptyExtractionResult,
    ExtractionResult,
    ExtractorType,
    PdfInput,
    RetryableExtractionError,
    TerminalExtractionError,
)
from memory_vault.content.extraction.pdf import MAX_PDF_BYTES, MAX_PDF_PAGES, PdfExtractor

_MEDIA_BOX = "[0 0 612 792]"


# --- fixture builders -----------------------------------------------------


def _pdf_string(value: str) -> str:
    """Escape a value as a PDF literal string, requiring ASCII-only input."""
    escaped = value.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    escaped.encode("ascii")  # raises UnicodeEncodeError, keeping fixtures ASCII-only
    return f"({escaped})"


def _content_stream(lines: list[str]) -> bytes:
    """Render lines with an uncompressed Helvetica text stream."""
    parts = ["BT", "/F1 12 Tf", "72 720 Td"]
    for index, line in enumerate(lines):
        if index:
            parts.append("0 -16 Td")
        parts.append(f"{_pdf_string(line)} Tj")
    parts.append("ET")
    return "\n".join(parts).encode("ascii")


def _make_text_pdf(
    pages: list[str],
    metadata: dict[str, str] | None = None,
    *,
    raw_metadata: dict[str, str] | None = None,
    info_object: bytes | None = None,
) -> bytes:
    """Build a minimal multi-page PDF with a real, uncompressed text layer.

    ``metadata`` values are written as quoted PDF literal strings.
    ``raw_metadata`` values are written verbatim (unquoted), so tests can emit
    deliberately malformed entries such as ``/Title 123``.
    ``info_object`` replaces the whole ``/Info`` object body with arbitrary raw
    bytes while the trailer still references it, so tests can emit a trailer
    ``/Info`` that is not a dictionary at all.
    """
    if info_object is not None and (metadata is not None or raw_metadata is not None):
        raise ValueError("info_object cannot be combined with metadata/raw_metadata")
    has_info = metadata is not None or raw_metadata is not None or info_object is not None
    page_count = len(pages)
    font_id = 3 + 2 * page_count
    info_id = font_id + 1
    kids = " ".join(f"{3 + 2 * index} 0 R" for index in range(page_count))

    objects: dict[int, bytes] = {
        1: b"<< /Type /Catalog /Pages 2 0 R >>",
        2: f"<< /Type /Pages /Kids [{kids}] /Count {page_count} >>".encode("ascii"),
        font_id: (
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
        ),
    }
    for index, text in enumerate(pages):
        page_id = 3 + 2 * index
        content_id = page_id + 1
        stream = _content_stream(text.split("\n"))
        objects[page_id] = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox {_MEDIA_BOX} "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> "
            f"/Contents {content_id} 0 R >>"
        ).encode("ascii")
        objects[content_id] = (
            f"<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"\nendstream"
        )

    largest_id = font_id
    if has_info:
        if info_object is not None:
            objects[info_id] = info_object
        else:
            entries = [f"/{key} {_pdf_string(value)}" for key, value in (metadata or {}).items()]
            entries.extend(f"/{key} {value}" for key, value in (raw_metadata or {}).items())
            objects[info_id] = f"<< {' '.join(entries)} >>".encode("ascii")
        largest_id = info_id

    out = bytearray(b"%PDF-1.4\n")
    offsets: dict[int, int] = {}
    for object_id in sorted(objects):
        offsets[object_id] = len(out)
        out += f"{object_id} 0 obj\n".encode("ascii")
        out += objects[object_id]
        out += b"\nendobj\n"

    xref_offset = len(out)
    size = largest_id + 1
    out += f"xref\n0 {size}\n".encode("ascii")
    out += b"0000000000 65535 f \n"
    for object_id in range(1, size):
        offset = offsets.get(object_id)
        if offset is None:
            out += b"0000000000 00000 f \n"
        else:
            out += f"{offset:010d} 00000 n \n".encode("ascii")

    trailer = f"<< /Size {size} /Root 1 0 R"
    if has_info:
        trailer += f" /Info {info_id} 0 R"
    trailer += " >>"
    out += f"trailer\n{trailer}\nstartxref\n{xref_offset}\n%%EOF\n".encode("ascii")
    return bytes(out)


def _make_blank_pdf(page_count: int) -> bytes:
    """Build a PDF of blank pages (no text layer)."""
    writer = PdfWriter()
    for _ in range(page_count):
        writer.add_blank_page(width=612, height=792)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def _make_encrypted_pdf(password: str) -> bytes:
    """Build a one-page text PDF encrypted with ``password``."""
    reader = PdfReader(io.BytesIO(_make_text_pdf(["secret page"])))
    writer = PdfWriter()
    writer.add_page(reader.pages[0])
    writer.encrypt(password)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


async def _extract(data: bytes, filename: str | None = None) -> ExtractionResult:
    """Run the extractor and narrow the result to a successful extraction."""
    result = await PdfExtractor().extract(PdfInput(data=data, filename=filename))
    assert isinstance(result, ExtractionResult)
    return result


def _page_text_error(exc: Exception) -> Callable[[PageObject], str]:
    """Return a ``PageObject.extract_text`` replacement that always raises ``exc``."""

    def _raise(self: PageObject) -> str:
        raise exc

    return _raise


# --- fixture integrity ----------------------------------------------------


def test_text_pdf_helper_creates_a_real_text_layer() -> None:
    pages = ["alpha", "beta\ngamma", "delta"]
    reader = PdfReader(io.BytesIO(_make_text_pdf(pages)))
    assert len(reader.pages) == 3
    assert [page.extract_text() for page in reader.pages] == pages


# --- content and metadata -------------------------------------------------


async def test_single_page_text() -> None:
    result = await _extract(_make_text_pdf(["Hello world"], {"Title": "Doc Title"}))
    assert result.content == "Hello world"
    assert result.title == "Doc Title"


async def test_title_from_filename_when_metadata_missing() -> None:
    data = _make_text_pdf(["content"])

    result = await _extract(data, filename="report.pdf")
    assert result.title == "report.pdf"

    result = await _extract(data)
    assert result.title is None

    result = await _extract(data, filename="   ")
    assert result.title is None


async def test_multi_page_content_and_offsets() -> None:
    expected = ["page1", "page2", "page3"]
    result = await _extract(_make_text_pdf(expected))

    assert result.content == "page1\n\npage2\n\npage3"
    assert result.metadata["page_count"] == 3

    pages = result.metadata["pages"]
    assert isinstance(pages, list)
    assert len(pages) == 3
    assert [entry["page_number"] for entry in pages] == [1, 2, 3]
    for entry in pages:
        page_text = expected[entry["page_number"] - 1]
        assert result.content[entry["start"] : entry["end"]] == page_text


async def test_blank_and_text_pages_mixed() -> None:
    result = await _extract(_make_text_pdf(["alpha", "", "gamma"]))

    assert result.content == "alpha\n\ngamma"

    pages = result.metadata["pages"]
    assert isinstance(pages, list)
    assert [entry["page_number"] for entry in pages] == [1, 3]

    expected = {1: "alpha", 3: "gamma"}
    for entry in pages:
        page_text = expected[entry["page_number"]]
        assert result.content[entry["start"] : entry["end"]] == page_text


async def test_no_text_layer_returns_empty() -> None:
    result = await PdfExtractor().extract(PdfInput(data=_make_blank_pdf(2)))
    assert isinstance(result, EmptyExtractionResult)
    assert result.reason == "NO_TEXT_LAYER"
    assert result.metadata == {"page_count": 2}


async def test_metadata_fields_iso_8601() -> None:
    data = _make_text_pdf(
        ["report body"],
        {
            "Title": "Quarterly Report",
            "Author": "Ada Lovelace",
            "Subject": "Q1 results",
            "CreationDate": "D:20240102030405Z",
        },
    )
    result = await _extract(data)

    assert result.metadata["author"] == "Ada Lovelace"
    assert result.metadata["subject"] == "Q1 results"

    creation_date = result.metadata["creation_date"]
    assert isinstance(creation_date, str)
    assert datetime.datetime.fromisoformat(creation_date) == datetime.datetime(
        2024, 1, 2, 3, 4, 5, tzinfo=datetime.UTC
    )
    assert not any(isinstance(value, datetime.datetime) for value in result.metadata.values())


async def test_malformed_creation_date_does_not_kill_extraction() -> None:
    # P1 regression: pypdf raises ValueError when it parses this metadata date.
    # Metadata is optional, so the textual content must still be extracted, and
    # one unparsable field must not discard the other (valid) fields.
    data = _make_text_pdf(
        ["report body"], {"Author": "Ada Lovelace", "CreationDate": "D:2024-01-02"}
    )

    result = await _extract(data)

    assert result.content == "report body"
    assert result.metadata["author"] == "Ada Lovelace"
    assert "creation_date" not in result.metadata


async def test_non_string_metadata_title_falls_back_to_filename() -> None:
    # /Title 123 is a PDF number, not a string; pypdf returns a non-str object.
    # The non-string value must be ignored instead of breaking extraction.
    data = _make_text_pdf(["Hello world"], raw_metadata={"Title": "123"})

    result = await _extract(data, filename="fallback.pdf")

    assert result.content == "Hello world"
    assert result.title == "fallback.pdf"


async def test_malformed_info_does_not_discard_extracted_text() -> None:
    # P1 regression: the trailer /Info points at a string instead of a
    # dictionary, so pypdf raises PdfReadError while resolving metadata.
    # Metadata is optional: the already extracted text must survive.
    data = _make_text_pdf(["real text"], info_object=b"(not a dictionary at all)")

    # Prove the fixture really triggers the metadata failure path.
    reader = PdfReader(io.BytesIO(data))
    with pytest.raises(PdfReadError):
        _ = reader.metadata

    result = await _extract(data)

    assert result.content == "real text"
    assert result.title is None
    assert result.metadata["page_count"] == 1
    assert result.metadata["pages"] == [{"page_number": 1, "start": 0, "end": len("real text")}]
    assert "author" not in result.metadata
    assert "title" not in result.metadata


# --- no text layer from the page API -------------------------------------


async def test_extract_text_returning_none_yields_empty_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _no_text(self: PageObject) -> None:
        return None

    monkeypatch.setattr(PageObject, "extract_text", _no_text)

    result = await PdfExtractor().extract(PdfInput(data=_make_text_pdf(["x"])))

    assert isinstance(result, EmptyExtractionResult)
    assert result.reason == "NO_TEXT_LAYER"


# --- failure paths --------------------------------------------------------


async def test_corrupted_pdf_is_terminal() -> None:
    # b"not a pdf" fails the signature check first (PDF_SIGNATURE_INVALID), so a
    # signature-valid but structurally broken document is required for CORRUPTED_PDF.
    with pytest.raises(TerminalExtractionError) as excinfo:
        await PdfExtractor().extract(PdfInput(data=b"%PDF-1.4\nthis is not a pdf at all\n"))

    assert isinstance(excinfo.value, TerminalExtractionError)
    assert not isinstance(excinfo.value, RetryableExtractionError)
    assert excinfo.value.code == "CORRUPTED_PDF"


async def test_invalid_signature() -> None:
    with pytest.raises(TerminalExtractionError) as excinfo:
        await PdfExtractor().extract(PdfInput(data=b"PK\x03\x04\x00garbage"))

    assert excinfo.value.code == "PDF_SIGNATURE_INVALID"


async def test_bom_prefix_accepted() -> None:
    pdf = _make_text_pdf(["bom page"], {"Title": "BOM Doc", "Author": "Ada"})
    plain = await _extract(pdf)
    with_bom = await _extract(b"\xef\xbb\xbf" + pdf)

    assert with_bom == plain


async def test_leading_whitespace_rejected() -> None:
    with pytest.raises(TerminalExtractionError) as excinfo:
        await PdfExtractor().extract(PdfInput(data=b"  " + _make_text_pdf(["x"])))

    assert excinfo.value.code == "PDF_SIGNATURE_INVALID"


async def test_encrypted_pdf_is_terminal() -> None:
    # ENCRYPTED_PDF is reserved for a real document whose empty-password
    # decryption fails. Nothing else (not even NotImplementedError) maps to it.
    with pytest.raises(TerminalExtractionError) as excinfo:
        await PdfExtractor().extract(PdfInput(data=_make_encrypted_pdf("secret")))

    assert excinfo.value.code == "ENCRYPTED_PDF"
    assert not isinstance(excinfo.value, RetryableExtractionError)


async def test_extract_text_raising_structural_error_is_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _boom(self: PageObject) -> str:
        raise ValueError("boom")

    monkeypatch.setattr(PageObject, "extract_text", _boom)

    with pytest.raises(TerminalExtractionError) as excinfo:
        await PdfExtractor().extract(PdfInput(data=_make_text_pdf(["x"])))

    assert excinfo.value.code == "CORRUPTED_PDF"
    assert not isinstance(excinfo.value, RetryableExtractionError)


async def test_extract_text_limit_reached_is_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # LimitReachedError means pypdf's decompression guard fired: terminal, with
    # its own code, and never retried.
    monkeypatch.setattr(
        PageObject, "extract_text", _page_text_error(LimitReachedError("decompression limit"))
    )

    with pytest.raises(TerminalExtractionError) as excinfo:
        await PdfExtractor().extract(PdfInput(data=_make_text_pdf(["x"])))

    assert excinfo.value.code == "PDF_LIMIT_REACHED"
    assert not isinstance(excinfo.value, RetryableExtractionError)


async def test_extract_text_parse_error_is_terminal_corrupted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Any other PyPdfError is a parse/structure problem: terminal corrupted PDF.
    monkeypatch.setattr(PageObject, "extract_text", _page_text_error(ParseError("parse")))

    with pytest.raises(TerminalExtractionError) as excinfo:
        await PdfExtractor().extract(PdfInput(data=_make_text_pdf(["x"])))

    assert excinfo.value.code == "CORRUPTED_PDF"
    assert not isinstance(excinfo.value, RetryableExtractionError)


async def test_extract_text_not_implemented_is_terminal_unsupported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # An unsupported stream filter is not proof of encryption, so it maps to
    # UNSUPPORTED_PDF and never to ENCRYPTED_PDF.
    monkeypatch.setattr(
        PageObject, "extract_text", _page_text_error(NotImplementedError("Unsupported filter"))
    )

    with pytest.raises(TerminalExtractionError) as excinfo:
        await PdfExtractor().extract(PdfInput(data=_make_text_pdf(["x"])))

    assert excinfo.value.code == "UNSUPPORTED_PDF"
    assert excinfo.value.code != "ENCRYPTED_PDF"
    assert not isinstance(excinfo.value, RetryableExtractionError)


async def test_memory_error_is_retryable(monkeypatch: pytest.MonkeyPatch) -> None:
    def _raise_memory_error(*args: object, **kwargs: object) -> None:
        raise MemoryError("simulated")

    monkeypatch.setattr(pdf_module, "PdfReader", _raise_memory_error)

    with pytest.raises(RetryableExtractionError) as excinfo:
        await PdfExtractor().extract(PdfInput(data=_make_text_pdf(["x"])))

    assert excinfo.value.code == "PDF_MEMORY"
    assert not isinstance(excinfo.value, TerminalExtractionError)


async def test_reader_construction_not_implemented_is_unsupported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # pypdf raises NotImplementedError for unsupported encryption *handlers*
    # too, but that does not prove the empty-password decrypt failed. Such a
    # document is UNSUPPORTED_PDF, never ENCRYPTED_PDF (ENCRYPTED_PDF stays
    # reserved for the real failed empty-password decrypt covered above).
    def _raise_not_implemented(*args: object, **kwargs: object) -> None:
        raise NotImplementedError("unsupported encryption")

    monkeypatch.setattr(pdf_module, "PdfReader", _raise_not_implemented)

    with pytest.raises(TerminalExtractionError) as excinfo:
        await PdfExtractor().extract(PdfInput(data=_make_text_pdf(["x"])))

    assert excinfo.value.code == "UNSUPPORTED_PDF"
    assert excinfo.value.code != "ENCRYPTED_PDF"
    assert not isinstance(excinfo.value, RetryableExtractionError)


async def test_unexpected_reader_error_is_not_disguised(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _raise_runtime_error(*args: object, **kwargs: object) -> None:
        raise RuntimeError("bug")

    monkeypatch.setattr(pdf_module, "PdfReader", _raise_runtime_error)

    with pytest.raises(RuntimeError, match="bug") as excinfo:
        await PdfExtractor().extract(PdfInput(data=_make_text_pdf(["x"])))

    assert not isinstance(excinfo.value, TerminalExtractionError)


async def test_empty_password_encryption_extracts() -> None:
    data = _make_encrypted_pdf("")
    # The fixture must really be encrypted; otherwise this test proves nothing.
    assert PdfReader(io.BytesIO(data)).is_encrypted is True

    result = await _extract(data)
    assert result.content == "secret page"


async def test_page_limit() -> None:
    # Exactly one page over the limit keeps the fixture small and fast.
    data = _make_blank_pdf(MAX_PDF_PAGES + 1)
    with pytest.raises(TerminalExtractionError) as excinfo:
        await PdfExtractor().extract(PdfInput(data=data))

    assert excinfo.value.code == "PDF_PAGE_LIMIT"


async def test_size_limit() -> None:
    # Already over MAX_PDF_BYTES, so it is rejected before any parsing attempt.
    data = b"%PDF-" + b"0" * MAX_PDF_BYTES
    with pytest.raises(TerminalExtractionError) as excinfo:
        await PdfExtractor().extract(PdfInput(data=data))

    assert excinfo.value.code == "PDF_TOO_LARGE"


@pytest.mark.parametrize(
    ("code", "build"),
    [
        ("PDF_SIGNATURE_INVALID", lambda: b"PK\x03\x04garbage"),
        ("PDF_TOO_LARGE", lambda: b"%PDF-" + b"0" * MAX_PDF_BYTES),
        ("CORRUPTED_PDF", lambda: b"%PDF-1.4\nthis is not a pdf at all\n"),
        ("ENCRYPTED_PDF", lambda: _make_encrypted_pdf("secret")),
        ("PDF_PAGE_LIMIT", lambda: _make_blank_pdf(MAX_PDF_PAGES + 1)),
    ],
    ids=["signature", "too_large", "corrupted", "encrypted", "page_limit"],
)
async def test_all_errors_are_terminal(code: str, build: Callable[[], bytes]) -> None:
    with pytest.raises(TerminalExtractionError) as excinfo:
        await PdfExtractor().extract(PdfInput(data=build()))

    assert excinfo.value.code == code
    assert not isinstance(excinfo.value, RetryableExtractionError)


# --- asynchrony and invariants -------------------------------------------


async def test_extraction_does_not_block_event_loop() -> None:
    # A multi-page document keeps the worker busy long enough for the loop to get
    # control. The assertion is counter-based, never wall-clock based.
    data = _make_text_pdf([f"page {index}" for index in range(200)])
    ticks = 0
    stop = asyncio.Event()

    async def spin() -> None:
        nonlocal ticks
        while not stop.is_set() and ticks < 10_000:
            ticks += 1
            await asyncio.sleep(0)

    task = asyncio.create_task(spin())
    await asyncio.sleep(0)  # let the counter task start before extraction
    baseline = ticks
    try:
        result = await _extract(data)
    finally:
        stop.set()
        await task

    assert result.metadata["page_count"] == 200
    assert ticks > baseline


def test_class_variables() -> None:
    assert PdfExtractor.extractor_type is ExtractorType.PDF
    assert PdfExtractor.version == 1


async def test_metadata_is_json_serializable() -> None:
    result = await _extract(_make_text_pdf(["one", "two", "three"]))
    payload = json.dumps(result.metadata)
    assert json.loads(payload) == result.metadata
