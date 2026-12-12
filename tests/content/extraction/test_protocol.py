"""Contract tests for ``memory_vault.content.extraction``.

Covers the ``ContentExtractor`` protocol, per-extractor class invariants, the
JSON serializability of every result shape, the frozen/slots guarantees of the
result dataclasses, the extraction error hierarchy and the deliberate absence
of a pypdf import from the package ``__init__``.

These tests are pure: PDFs are generated in memory from raw bytes, and no
database, network or filesystem I/O is involved.
"""

import dataclasses
import io
import json
import os
import subprocess
import sys
import typing
from pathlib import Path

import pytest
from pypdf import PdfWriter

import memory_vault
from memory_vault.content.extraction import (
    ContentExtractor,
    EmptyExtractionResult,
    ExtractionError,
    ExtractionResult,
    ExtractorType,
    PdfInput,
    RetryableExtractionError,
    TerminalExtractionError,
    TextExtractor,
    TextInput,
)
from memory_vault.content.extraction.pdf import PdfExtractor

# --- fixture builders -----------------------------------------------------


def _make_text_pdf(text: str) -> bytes:
    """Build a one-page PDF with a real, uncompressed Helvetica text layer."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("ascii")
    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
        ),
        (
            b"<< /Length "
            + str(len(stream)).encode("ascii")
            + b" >>\nstream\n"
            + stream
            + b"\nendstream"
        ),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    ]

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for object_id, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{object_id} 0 obj\n".encode("ascii") + body + b"\nendobj\n"

    xref_offset = len(out)
    size = len(objects) + 1
    out += f"xref\n0 {size}\n0000000000 65535 f \n".encode("ascii")
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode("ascii")
    trailer = f"<< /Size {size} /Root 1 0 R >>"
    out += f"trailer\n{trailer}\nstartxref\n{xref_offset}\n%%EOF\n".encode("ascii")
    return bytes(out)


def _make_blank_pdf() -> bytes:
    """Build a one-page PDF without a text layer."""
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


# --- typed protocol conformance helpers -----------------------------------


def _accepts_text_extractor(extractor: ContentExtractor[TextInput]) -> ContentExtractor[TextInput]:
    return extractor


def _accepts_pdf_extractor(extractor: ContentExtractor[PdfInput]) -> ContentExtractor[PdfInput]:
    return extractor


# --- structural conformance ----------------------------------------------


def test_extractors_satisfy_content_extractor_statically() -> None:
    # The annotated helpers are the static proof: mypy rejects a concrete class
    # that does not satisfy the protocol. The runtime assertions check that the
    # helpers return the same instance and that runtime conformance agrees.
    text_extractor = TextExtractor()
    pdf_extractor = PdfExtractor()

    assert _accepts_text_extractor(text_extractor) is text_extractor
    assert _accepts_pdf_extractor(pdf_extractor) is pdf_extractor
    assert isinstance(text_extractor, ContentExtractor)
    assert isinstance(pdf_extractor, ContentExtractor)


def test_extractors_conform_to_protocol_members() -> None:
    text_extractor = TextExtractor()
    pdf_extractor = PdfExtractor()
    members = typing.get_protocol_members(ContentExtractor)

    assert members == {"extractor_type", "version", "extract"}

    # ContentExtractor is @runtime_checkable, so isinstance() returns a bool
    # after checking every protocol member on the concrete instance.
    assert isinstance(text_extractor, ContentExtractor) is True
    assert isinstance(pdf_extractor, ContentExtractor) is True

    for extractor in (text_extractor, pdf_extractor):
        for member in members:
            assert hasattr(extractor, member), member

        # Data members are checked by presence (callable() covers the coroutine).
        assert hasattr(extractor, "extractor_type")
        assert hasattr(extractor, "version")
        assert callable(extractor.extract)


# --- class invariants -----------------------------------------------------


def test_extractor_type_and_version_invariants() -> None:
    text_extractor = TextExtractor()
    pdf_extractor = PdfExtractor()

    for extractor in (text_extractor, pdf_extractor):
        assert isinstance(extractor.version, int)
        assert extractor.version >= 1
        assert isinstance(extractor.extractor_type, ExtractorType)

    assert text_extractor.extractor_type is ExtractorType.TEXT
    assert pdf_extractor.extractor_type is ExtractorType.PDF
    assert {text_extractor.extractor_type, pdf_extractor.extractor_type} <= set(ExtractorType)
    assert len({text_extractor.extractor_type, pdf_extractor.extractor_type}) == 2


# --- JSON serializability of every result shape ---------------------------


async def test_text_success_metadata_is_json_serializable() -> None:
    result = await TextExtractor().extract(TextInput(text="see https://example.com/x"))
    assert isinstance(result, ExtractionResult)
    assert json.loads(json.dumps(result.metadata)) == {"links": ["https://example.com/x"]}


async def test_text_empty_metadata_is_json_serializable() -> None:
    result = await TextExtractor().extract(TextInput(text="   "))
    assert isinstance(result, EmptyExtractionResult)
    assert result.reason == "EMPTY_TEXT"
    assert json.loads(json.dumps(result.metadata)) == {}


async def test_pdf_success_metadata_is_json_serializable() -> None:
    result = await PdfExtractor().extract(
        PdfInput(data=_make_text_pdf("Hello world"), filename="report.pdf")
    )
    assert isinstance(result, ExtractionResult)
    assert json.loads(json.dumps(result.metadata)) == result.metadata
    assert result.metadata["page_count"] == 1


async def test_pdf_no_text_layer_metadata_is_json_serializable() -> None:
    result = await PdfExtractor().extract(PdfInput(data=_make_blank_pdf()))
    assert isinstance(result, EmptyExtractionResult)
    assert result.reason == "NO_TEXT_LAYER"
    assert json.loads(json.dumps(result.metadata)) == {"page_count": 1}


# --- result dataclass guarantees ------------------------------------------


async def test_result_dataclasses_are_frozen_and_slotted() -> None:
    text_success = await TextExtractor().extract(TextInput(text="Hello"))
    text_empty = await TextExtractor().extract(TextInput(text=""))
    pdf_success = await PdfExtractor().extract(PdfInput(data=_make_text_pdf("Hello")))
    pdf_empty = await PdfExtractor().extract(PdfInput(data=_make_blank_pdf()))

    results = (text_success, text_empty, pdf_success, pdf_empty)
    for result in results:
        assert not hasattr(result, "__dict__")

    for result, field_name in (
        (text_success, "content"),
        (pdf_success, "content"),
        (text_empty, "reason"),
        (pdf_empty, "reason"),
    ):
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(result, field_name, "mutated")


# --- error contract -------------------------------------------------------


def test_terminal_error_contract() -> None:
    error = TerminalExtractionError("X", "msg")

    assert error.code == "X"
    assert error.message == "msg"
    assert "X" in str(error)
    assert "msg" in str(error)
    assert error.args == ("X", "msg")
    assert isinstance(error, ExtractionError)


def test_retryable_error_is_not_terminal() -> None:
    error = RetryableExtractionError("Y")

    assert isinstance(error, ExtractionError)
    assert not isinstance(error, TerminalExtractionError)
    assert error.code == "Y"
    assert error.message is None
    assert error.args == ("Y", None)
    assert str(error) == "Y"


# --- package import hygiene -----------------------------------------------


def test_package_import_does_not_load_pypdf() -> None:
    module_file = memory_vault.__file__
    assert module_file is not None
    src_dir = str(Path(module_file).resolve().parents[1])

    env = dict(os.environ)
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (src_dir, existing)))

    script = (
        "import sys\n"
        "import memory_vault.content.extraction\n"
        "assert 'pypdf' not in sys.modules, sorted(m for m in sys.modules if 'pypdf' in m)\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
