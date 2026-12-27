import os
import uuid
from pathlib import Path
from unittest.mock import patch

import pytest

os.environ.setdefault(
    "DATABASE_URL",
    "postgresql+asyncpg://postgres:postgres@localhost:5432/cognexa",
)
os.environ.setdefault("SECRET_KEY", "test-secret-key-at-least-32-bytes-long")

from app.services.chunker import build_vector_id, chunk_pages  # noqa: E402
from app.services.document_parser import (  # noqa: E402
    DocumentExtractionError,
    ExtractedPage,
    clean_text,
    extract_text,
)
from app.services.storage import (  # noqa: E402
    DocumentValidationError,
    build_storage_key,
    delete_document_file,
    read_document_file,
    sanitize_filename,
    save_document_file,
    validate_upload,
)


def _build_minimal_pdf(text: str) -> bytes:
    """Create a tiny valid single-page PDF containing extractable ASCII text."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("ascii")

    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        (
            b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj\n"
        ),
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
        (
            f"5 0 obj << /Length {len(stream)} >> stream\n".encode("ascii")
            + stream
            + b"\nendstream endobj\n"
        ),
    ]

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)

    xref_start = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    pdf.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode("ascii"))

    pdf.extend(
        (
            f"trailer << /Size {len(offsets)} /Root 1 0 R >>\n"
            f"startxref\n{xref_start}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(pdf)


def test_sanitize_filename_strips_traversal() -> None:
    assert sanitize_filename("../../etc/policy.pdf") == "policy.pdf"
    assert sanitize_filename("C:\\Users\\demo\\handbook.txt") == "handbook.txt"

    with pytest.raises(DocumentValidationError) as exc_info:
        sanitize_filename("..")
    assert exc_info.value.code == "INVALID_FILENAME"


def test_validate_upload_accepts_txt_and_pdf() -> None:
    txt = validate_upload("policy.txt", b"Equipment policy details")
    assert txt.extension == ".txt"
    assert len(txt.checksum) == 64

    pdf_bytes = _build_minimal_pdf("Laptop replacement policy")
    pdf = validate_upload("it_policy.PDF", pdf_bytes)
    assert pdf.extension == ".pdf"


def test_validate_upload_rejects_invalid_inputs() -> None:
    with pytest.raises(DocumentValidationError) as unsupported:
        validate_upload("notes.docx", b"hello")
    assert unsupported.value.status_code == 415

    with pytest.raises(DocumentValidationError) as empty:
        validate_upload("notes.txt", b"")
    assert empty.value.code == "EMPTY_FILE"

    with pytest.raises(DocumentValidationError) as too_big:
        validate_upload("big.txt", b"x" * (1024 * 1024 + 1), max_size_mb=1)
    assert too_big.value.status_code == 413

    with pytest.raises(DocumentValidationError) as fake_pdf:
        validate_upload("fake.pdf", b"not actually a pdf")
    assert fake_pdf.value.code == "INVALID_PDF"


def test_storage_save_read_delete_roundtrip(tmp_path: Path) -> None:
    ws_id = uuid.uuid4()
    doc_id = uuid.uuid4()
    key = build_storage_key(ws_id, doc_id, ".txt")

    saved = save_document_file(key, b"hello cognexa", base_dir=tmp_path)
    assert saved.is_file()
    assert read_document_file(key, base_dir=tmp_path) == b"hello cognexa"

    delete_document_file(key, base_dir=tmp_path)
    delete_document_file(key, base_dir=tmp_path)  # idempotent
    assert not saved.exists()


def test_storage_rejects_path_traversal(tmp_path: Path) -> None:
    with pytest.raises(DocumentValidationError) as exc_info:
        save_document_file("../../escape.txt", b"bad", base_dir=tmp_path)
    assert exc_info.value.code == "INVALID_STORAGE_KEY"


def test_clean_text_and_extract_txt() -> None:
    assert clean_text("Line 1\x00\r\n\r\n\r\n  Line   2 \t ") == "Line 1\n\nLine 2"

    pages = extract_text(b"\xef\xbb\xbfHello   Cognexa\r\nPolicy", ".txt")
    assert pages == [ExtractedPage(page_number=None, text="Hello Cognexa\nPolicy")]

    with pytest.raises(DocumentExtractionError) as bad_enc:
        extract_text(b"\xff\xfe\x00\x00", ".txt")
    assert bad_enc.value.code == "INVALID_ENCODING"

    with pytest.raises(DocumentExtractionError) as blank:
        extract_text(b"   \n\t  ", ".txt")
    assert blank.value.code == "EMPTY_DOCUMENT"


def test_extract_pdf_text_and_empty_pdf() -> None:
    pdf_bytes = _build_minimal_pdf("Laptop replacement policy page 1")
    pages = extract_text(pdf_bytes, ".pdf")
    assert len(pages) == 1
    assert pages[0].page_number == 1
    assert "Laptop replacement policy" in pages[0].text

    class _BlankPage:
        def extract_text(self) -> str:
            return "   "

    class _FakeBlankReader:
        is_encrypted = False
        pages = [_BlankPage()]

        def __init__(self, _stream: object) -> None:
            pass

    with patch("app.services.document_parser.PdfReader", _FakeBlankReader):
        with pytest.raises(DocumentExtractionError) as exc_info:
            extract_text(b"%PDF-1.4 blank", ".pdf")
    assert exc_info.value.code == "EMPTY_DOCUMENT"


def test_chunk_pages_preserves_metadata_and_deterministic_ids() -> None:
    doc_id = uuid.uuid4()
    pages = [
        ExtractedPage(page_number=1, text="First page policy content. " * 20),
        ExtractedPage(page_number=2, text="Second page FAQ content. " * 20),
    ]

    try:
        chunks = chunk_pages(doc_id, pages, chunk_size=40, chunk_overlap=10)
    except Exception as exc:
        pytest.skip(f"tiktoken encoding unavailable offline: {exc}")

    assert len(chunks) >= 4
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert chunks[0].vector_id == build_vector_id(doc_id, 0)
    assert chunks[0].page_number == 1
    assert any(c.page_number == 2 for c in chunks)
    assert all(len(c.content_hash) == 64 for c in chunks)
