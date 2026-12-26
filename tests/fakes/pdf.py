"""Small valid PDF fixtures shared by storage/worker/extraction tests.

The builder mirrors the minimal uncompressed Helvetica text PDF generator in
``tests/content/extraction/test_pdf.py`` (few hundred bytes, real text layer).
"""

import io

from pypdf import PdfReader, PdfWriter

_MEDIA_BOX = "[0 0 612 792]"


def _pdf_string(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    escaped.encode("ascii")
    return f"({escaped})"


def _content_stream(lines: list[str]) -> bytes:
    parts = ["BT", "/F1 12 Tf", "72 720 Td"]
    for index, line in enumerate(lines):
        if index:
            parts.append("0 -16 Td")
        parts.append(f"{_pdf_string(line)} Tj")
    parts.append("ET")
    return "\n".join(parts).encode("ascii")


def make_text_pdf(pages: list[str] | None = None) -> bytes:
    if pages is None:
        pages = ["Hello Memory Vault"]
    page_count = len(pages)
    font_id = 3 + 2 * page_count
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

    out = bytearray(b"%PDF-1.4\n")
    offsets: dict[int, int] = {}
    for object_id in sorted(objects):
        offsets[object_id] = len(out)
        out += f"{object_id} 0 obj\n".encode("ascii")
        out += objects[object_id]
        out += b"\nendobj\n"

    xref_offset = len(out)
    size = font_id + 1
    out += f"xref\n0 {size}\n".encode("ascii")
    out += b"0000000000 65535 f \n"
    for object_id in range(1, size):
        offset = offsets.get(object_id)
        if offset is None:
            out += b"0000000000 00000 f \n"
        else:
            out += f"{offset:010d} 00000 n \n".encode("ascii")

    out += (f"trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n").encode(
        "ascii"
    )
    return bytes(out)


def make_encrypted_pdf(password: str) -> bytes:
    reader = PdfReader(io.BytesIO(make_text_pdf(["secret page"])))
    writer = PdfWriter()
    writer.add_page(reader.pages[0])
    writer.encrypt(password)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()
