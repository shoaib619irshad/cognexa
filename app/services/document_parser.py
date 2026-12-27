import io
import re
from dataclasses import dataclass

from pypdf import PdfReader
from pypdf.errors import PdfReadError

_MULTI_SPACE_RE = re.compile(r"[ \t\f\v]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


class DocumentExtractionError(Exception):
    """Raised when text cannot be extracted cleanly from a document."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class ExtractedPage:
    page_number: int | None
    text: str


def clean_text(raw_text: str) -> str:
    """Normalize line endings, strip null bytes, and collapse noisy whitespace."""
    text = raw_text.replace("\x00", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    normalized = "\n".join(lines)
    normalized = _MULTI_NEWLINE_RE.sub("\n\n", normalized)
    return normalized.strip()


def _extract_txt(data: bytes) -> list[ExtractedPage]:
    try:
        decoded = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DocumentExtractionError(
            code="INVALID_ENCODING",
            message="Text files must be encoded in UTF-8.",
        ) from exc

    cleaned = clean_text(decoded)
    if not cleaned:
        raise DocumentExtractionError(
            code="EMPTY_DOCUMENT",
            message="No readable text found in the uploaded file.",
        )
    return [ExtractedPage(page_number=None, text=cleaned)]


def _extract_pdf(data: bytes) -> list[ExtractedPage]:
    try:
        reader = PdfReader(io.BytesIO(data))
    except PdfReadError as exc:
        raise DocumentExtractionError(
            code="CORRUPT_PDF",
            message="Unable to read the PDF file. It may be corrupted.",
        ) from exc

    if reader.is_encrypted:
        raise DocumentExtractionError(
            code="ENCRYPTED_PDF",
            message="Encrypted or password-protected PDFs are not supported.",
        )

    pages: list[ExtractedPage] = []
    for index, page in enumerate(reader.pages, start=1):
        try:
            raw_text = page.extract_text() or ""
        except Exception as exc:
            raise DocumentExtractionError(
                code="PDF_EXTRACTION_FAILED",
                message=f"Failed to extract text from PDF page {index}.",
            ) from exc

        cleaned = clean_text(raw_text)
        if cleaned:
            pages.append(ExtractedPage(page_number=index, text=cleaned))

    if not pages:
        raise DocumentExtractionError(
            code="EMPTY_DOCUMENT",
            message=(
                "No extractable text found in the PDF. "
                "Scanned or image-only PDFs are not supported in this version."
            ),
        )

    return pages


def extract_text(data: bytes, extension: str) -> list[ExtractedPage]:
    """Extract cleaned text pages from a supported PDF or TXT file."""
    ext = extension.lower()
    if ext == ".txt":
        return _extract_txt(data)
    if ext == ".pdf":
        return _extract_pdf(data)
    raise DocumentExtractionError(
        code="UNSUPPORTED_FILE_TYPE",
        message=f"Unsupported file extension: {ext}",
    )
