import hashlib
import uuid
from dataclasses import dataclass
from pathlib import Path

from app.core.config import get_settings

ALLOWED_EXTENSIONS = {".pdf", ".txt"}


class DocumentValidationError(Exception):
    """Raised when an uploaded document fails validation."""

    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True)
class ValidatedUpload:
    filename: str
    extension: str
    content: bytes
    checksum: str


def sanitize_filename(raw_filename: str | None) -> str:
    """Strip any directory components from a client-supplied filename."""
    if not raw_filename:
        raise DocumentValidationError(
            code="MISSING_FILENAME",
            message="Uploaded file must have a filename.",
        )
    # Normalize Windows and POSIX separators before extracting basename.
    cleaned = raw_filename.replace("\\", "/").split("/")[-1].strip()
    if not cleaned or cleaned in {".", ".."}:
        raise DocumentValidationError(
            code="INVALID_FILENAME",
            message="Uploaded filename is invalid.",
        )
    return cleaned[:255]


def compute_checksum(content: bytes) -> str:
    """Return the SHA-256 hex digest for uploaded file bytes."""
    return hashlib.sha256(content).hexdigest()


def validate_upload(
    raw_filename: str | None,
    content: bytes,
    max_size_mb: int | None = None,
) -> ValidatedUpload:
    """Validate filename, extension, size, emptiness, and basic PDF signature."""
    settings = get_settings()
    limit_mb = settings.max_upload_size_mb if max_size_mb is None else max_size_mb
    max_bytes = limit_mb * 1024 * 1024

    filename = sanitize_filename(raw_filename)
    extension = Path(filename).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise DocumentValidationError(
            code="UNSUPPORTED_FILE_TYPE",
            message="Only PDF (.pdf) and plain-text (.txt) files are supported.",
            status_code=415,
        )

    if not content:
        raise DocumentValidationError(
            code="EMPTY_FILE",
            message="Uploaded file is empty.",
        )

    if len(content) > max_bytes:
        raise DocumentValidationError(
            code="FILE_TOO_LARGE",
            message=f"File exceeds the maximum allowed size of {limit_mb} MB.",
            status_code=413,
        )

    if extension == ".pdf" and not content.lstrip().startswith(b"%PDF-"):
        raise DocumentValidationError(
            code="INVALID_PDF",
            message="File does not appear to be a valid PDF document.",
        )

    return ValidatedUpload(
        filename=filename,
        extension=extension,
        content=content,
        checksum=compute_checksum(content),
    )


def build_storage_key(
    workspace_id: uuid.UUID,
    document_id: uuid.UUID,
    extension: str,
) -> str:
    """Build a safe, deterministic relative storage key isolated by workspace."""
    ext = extension.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise DocumentValidationError(
            code="UNSUPPORTED_FILE_TYPE",
            message="Only PDF (.pdf) and plain-text (.txt) files are supported.",
            status_code=415,
        )
    return f"{workspace_id}/{document_id}{ext}"


def _resolve_storage_path(storage_key: str, base_dir: Path | None = None) -> Path:
    root = (base_dir or Path(get_settings().upload_dir)).resolve()
    target = (root / storage_key).resolve()
    if not target.is_relative_to(root):
        raise DocumentValidationError(
            code="INVALID_STORAGE_KEY",
            message="Invalid document storage path.",
        )
    return target


def save_document_file(
    storage_key: str,
    content: bytes,
    base_dir: Path | None = None,
) -> Path:
    """Persist uploaded document bytes outside static/executable paths."""
    target = _resolve_storage_path(storage_key, base_dir=base_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)
    return target


def read_document_file(storage_key: str, base_dir: Path | None = None) -> bytes:
    """Read raw document bytes from local storage."""
    target = _resolve_storage_path(storage_key, base_dir=base_dir)
    if not target.is_file():
        raise FileNotFoundError(f"Stored document file not found: {storage_key}")
    return target.read_bytes()


def delete_document_file(storage_key: str, base_dir: Path | None = None) -> None:
    """Delete a stored document file if it exists."""
    target = _resolve_storage_path(storage_key, base_dir=base_dir)
    target.unlink(missing_ok=True)
