import os
import threading
from pathlib import Path

import pytest

from fakes.pdf import make_encrypted_pdf, make_text_pdf
from memory_vault.content.extraction import (
    EmptyExtractionResult,
    ExtractionResult,
    ExtractorType,
    PdfInput,
    RetryableExtractionError,
    StoredPdfInput,
    TerminalExtractionError,
)
from memory_vault.content.extraction.pdf import MAX_PDF_BYTES, PdfExtractor

BOM = b"\xef\xbb\xbf"


def _write(tmp_path: Path, data: bytes, name: str = "doc.pdf") -> Path:
    path = tmp_path / name
    path.write_bytes(data)
    return path


def test_stored_pdf_input_defaults_and_export() -> None:
    path = Path("/tmp/example.pdf")
    source = StoredPdfInput(path=path, size_bytes=123)

    assert source.path == path
    assert source.size_bytes == 123
    assert source.sha256 is None
    assert source.mime_type is None
    assert source.filename is None


def test_pdf_input_is_unchanged() -> None:
    source = PdfInput(data=b"%PDF-1.4")

    assert source.data == b"%PDF-1.4"
    assert source.mime_type is None
    assert source.filename is None


async def test_stored_pdf_input_extracts_from_path(tmp_path: Path) -> None:
    data = make_text_pdf(["alpha", "beta"])
    path = _write(tmp_path, data)

    result = await PdfExtractor().extract(
        StoredPdfInput(path=path, size_bytes=len(data), filename="stored.pdf")
    )

    assert isinstance(result, ExtractionResult)
    assert result.content == "alpha\n\nbeta"
    assert result.title == "stored.pdf"
    assert result.metadata["page_count"] == 2


async def test_stored_pdf_input_accepts_single_bom(tmp_path: Path) -> None:
    data = BOM + make_text_pdf(["bom page"])
    path = _write(tmp_path, data)

    result = await PdfExtractor().extract(StoredPdfInput(path=path, size_bytes=len(data)))

    assert isinstance(result, ExtractionResult)
    assert result.content == "bom page"


async def test_stored_pdf_input_rejects_double_bom(tmp_path: Path) -> None:
    data = BOM + BOM + make_text_pdf(["page"])
    path = _write(tmp_path, data)

    with pytest.raises(TerminalExtractionError) as exc_info:
        await PdfExtractor().extract(StoredPdfInput(path=path, size_bytes=len(data)))

    assert exc_info.value.code == "PDF_SIGNATURE_INVALID"


async def test_stored_pdf_input_blank_pdf_returns_empty(tmp_path: Path) -> None:
    data = make_text_pdf([""])
    path = _write(tmp_path, data)

    result = await PdfExtractor().extract(StoredPdfInput(path=path, size_bytes=len(data)))

    assert isinstance(result, EmptyExtractionResult)
    assert result.reason == "NO_TEXT_LAYER"


async def test_stored_pdf_input_rejects_declared_size_over_limit(tmp_path: Path) -> None:
    data = make_text_pdf(["page"])
    path = _write(tmp_path, data)

    with pytest.raises(TerminalExtractionError) as exc_info:
        await PdfExtractor().extract(StoredPdfInput(path=path, size_bytes=MAX_PDF_BYTES + 1))

    assert exc_info.value.code == "PDF_TOO_LARGE"


async def test_stored_pdf_input_rejects_actual_size_over_limit(tmp_path: Path) -> None:
    path = tmp_path / "huge.pdf"
    with path.open("wb") as handle:
        handle.truncate(MAX_PDF_BYTES + 1)
    assert os.fstat(path.open("rb").fileno()).st_size == MAX_PDF_BYTES + 1

    with pytest.raises(TerminalExtractionError) as exc_info:
        await PdfExtractor().extract(StoredPdfInput(path=path, size_bytes=10))

    assert exc_info.value.code == "PDF_TOO_LARGE"


async def test_stored_pdf_input_signature_invalid(tmp_path: Path) -> None:
    data = b"not a pdf"
    path = _write(tmp_path, data)

    with pytest.raises(TerminalExtractionError) as exc_info:
        await PdfExtractor().extract(StoredPdfInput(path=path, size_bytes=len(data)))

    assert exc_info.value.code == "PDF_SIGNATURE_INVALID"


async def test_stored_pdf_input_corrupted_and_encrypted_codes(tmp_path: Path) -> None:
    corrupt = b"%PDF-1.4\nthis is not a pdf at all\n"
    corrupt_path = _write(tmp_path, corrupt, "corrupt.pdf")

    with pytest.raises(TerminalExtractionError) as corrupt_exc:
        await PdfExtractor().extract(StoredPdfInput(path=corrupt_path, size_bytes=len(corrupt)))

    assert corrupt_exc.value.code == "CORRUPTED_PDF"

    encrypted = make_encrypted_pdf("secret")
    encrypted_path = _write(tmp_path, encrypted, "encrypted.pdf")

    with pytest.raises(TerminalExtractionError) as encrypted_exc:
        await PdfExtractor().extract(StoredPdfInput(path=encrypted_path, size_bytes=len(encrypted)))

    assert encrypted_exc.value.code == "ENCRYPTED_PDF"


async def test_stored_pdf_input_closes_file_after_extraction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = make_text_pdf(["close me"])
    path = _write(tmp_path, data)
    readers: list[object] = []
    original = PdfExtractor._extract_reader

    def capturing(self: PdfExtractor, reader: object, filename: str | None) -> object:
        readers.append(reader)
        return original(self, reader, filename)  # type: ignore[arg-type]

    monkeypatch.setattr(PdfExtractor, "_extract_reader", capturing)

    await PdfExtractor().extract(StoredPdfInput(path=path, size_bytes=len(data)))

    assert len(readers) == 1
    stream = readers[0].stream  # type: ignore[attr-defined]
    assert stream.closed


async def test_pdf_extractor_still_handles_bytes_input() -> None:
    data = make_text_pdf(["still bytes"])

    result = await PdfExtractor().extract(PdfInput(data=data, filename="bytes.pdf"))

    assert isinstance(result, ExtractionResult)
    assert result.content == "still bytes"
    assert result.title == "bytes.pdf"


def test_pdf_extractor_wiring_metadata() -> None:
    extractor = PdfExtractor()

    assert extractor.extractor_type is ExtractorType.PDF
    assert extractor.version == 1


async def test_stored_pdf_path_parsing_runs_off_event_loop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = make_text_pdf(["threaded parse"])
    path = _write(tmp_path, data)
    main_thread = threading.get_ident()
    threads: list[int] = []
    original_open_reader = PdfExtractor._open_reader

    def recording_open_reader(stream: object) -> object:
        threads.append(threading.get_ident())
        return original_open_reader(stream)  # type: ignore[arg-type]

    monkeypatch.setattr(
        PdfExtractor,
        "_open_reader",
        staticmethod(recording_open_reader),
    )

    result = await PdfExtractor().extract(StoredPdfInput(path=path, size_bytes=len(data)))

    assert isinstance(result, ExtractionResult)
    assert result.content == "threaded parse"
    assert len(threads) == 1
    assert threads[0] != main_thread


async def test_stored_pdf_input_io_error_is_retryable(tmp_path: Path) -> None:
    missing = tmp_path / "deleted-before-read.pdf"
    missing.write_bytes(make_text_pdf(["gone"]))
    missing.unlink()

    with pytest.raises(RetryableExtractionError) as exc_info:
        await PdfExtractor().extract(StoredPdfInput(path=missing, size_bytes=10))

    assert exc_info.value.code == "PDF_IO_ERROR"
