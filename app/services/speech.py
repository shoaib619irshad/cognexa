import asyncio
import re
import tempfile
import threading
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

from app.core.config import get_settings
from app.services.embeddings import ProviderConfigurationError

ALLOWED_AUDIO_EXTENSIONS = {".webm", ".wav", ".mp3", ".m4a", ".ogg"}

_MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_CODE_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
_HEADING_RE = re.compile(r"^\s*#{1,6}\s+", re.MULTILINE)
_BULLET_RE = re.compile(r"^\s*[-*]\s+", re.MULTILINE)
_INLINE_FORMATTING_RE = re.compile(r"[*_`~]+")


class SpeechValidationError(Exception):
    """Raised when an audio upload or speech request fails validation."""

    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True)
class TranscriptionResult:
    transcript: str
    provider: str
    model: str
    language: str | None = None
    duration_seconds: float | None = None


class STTProvider(Protocol):
    async def transcribe(
        self,
        audio_bytes: bytes,
        extension: str,
    ) -> TranscriptionResult: ...


class TTSProvider(Protocol):
    media_type: str

    async def synthesize(self, text: str) -> bytes: ...


def validate_audio_upload(
    raw_filename: str | None,
    content: bytes,
    max_size_mb: int | None = None,
) -> tuple[str, bytes]:
    """Validate audio filename extension, non-emptiness, and configured size limit."""
    settings = get_settings()
    limit_mb = settings.max_audio_size_mb if max_size_mb is None else max_size_mb
    max_bytes = limit_mb * 1024 * 1024

    if not raw_filename:
        raise SpeechValidationError(
            code="MISSING_FILENAME",
            message="Uploaded audio file must have a filename.",
        )

    cleaned_name = raw_filename.replace("\\", "/").split("/")[-1].strip()
    extension = Path(cleaned_name).suffix.lower()
    if extension not in ALLOWED_AUDIO_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_AUDIO_EXTENSIONS))
        raise SpeechValidationError(
            code="UNSUPPORTED_AUDIO_TYPE",
            message=f"Unsupported audio format. Allowed: {allowed}.",
            status_code=415,
        )

    if not content:
        raise SpeechValidationError(
            code="EMPTY_AUDIO",
            message="Uploaded audio file is empty.",
        )

    if len(content) > max_bytes:
        raise SpeechValidationError(
            code="AUDIO_TOO_LARGE",
            message=f"Audio exceeds the maximum allowed size of {limit_mb} MB.",
            status_code=413,
        )

    return extension, content


def strip_markdown_for_speech(text: str, max_chars: int = 2000) -> str:
    """Clean markdown tokens so TTS reads answers naturally."""
    cleaned = _CODE_BLOCK_RE.sub(" (code snippet omitted) ", text)
    cleaned = _MARKDOWN_LINK_RE.sub(r"\1", cleaned)
    cleaned = _HEADING_RE.sub("", cleaned)
    cleaned = _BULLET_RE.sub("", cleaned)
    cleaned = _INLINE_FORMATTING_RE.sub("", cleaned)
    cleaned = " ".join(cleaned.split())
    if len(cleaned) <= max_chars:
        return cleaned
    truncated = cleaned[:max_chars].rsplit(" ", 1)[0].strip()
    return f"{truncated}..." if truncated else cleaned[:max_chars]


class FasterWhisperSTTProvider:
    """Local Whisper transcription adapter powered by faster-whisper."""

    def __init__(
        self,
        *,
        model_name: str,
        device: str = "cpu",
        compute_type: str = "int8",
        max_duration_seconds: int = 120,
    ) -> None:
        self._model_name = model_name
        self._device = device
        self._compute_type = compute_type
        self._max_duration_seconds = max_duration_seconds
        self._model: Any = None
        self._lock = threading.Lock()

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise ProviderConfigurationError(
                    code="STT_NOT_INSTALLED",
                    message=(
                        "faster-whisper is not installed. "
                        "Run: uv add faster-whisper"
                    ),
                ) from exc
            self._model = WhisperModel(
                self._model_name,
                device=self._device,
                compute_type=self._compute_type,
            )
            return self._model

    def _decode_audio_16k(self, audio_path: Path) -> Any:
        """Decode audio into 16 kHz mono float32 samples using PyAV directly.

        Avoids faster-whisper 1.2.x's metadata_errors='ignore' kwarg which was
        removed in newer PyAV releases (e.g. av>=19).
        """
        import av
        import numpy as np

        resampler = av.audio.resampler.AudioResampler(
            format="fltp",
            layout="mono",
            rate=16000,
        )
        chunks: list[Any] = []
        try:
            with av.open(str(audio_path), mode="r") as container:
                if not container.streams.audio:
                    raise SpeechValidationError(
                        code="INVALID_AUDIO",
                        message="Uploaded file does not contain an audio stream.",
                    )
                for frame in container.decode(audio=0):
                    for resampled in resampler.resample(frame):
                        chunks.append(resampled.to_ndarray()[0])
                for resampled in resampler.resample(None):
                    chunks.append(resampled.to_ndarray()[0])
        except SpeechValidationError:
            raise
        except Exception as exc:
            raise SpeechValidationError(
                code="INVALID_AUDIO",
                message="Unable to decode the uploaded audio file.",
            ) from exc

        if not chunks:
            raise SpeechValidationError(
                code="EMPTY_AUDIO",
                message="Uploaded audio contains no decodable samples.",
            )
        return np.concatenate(chunks).astype(np.float32)

    def _transcribe_sync(
        self,
        audio_bytes: bytes,
        extension: str,
    ) -> TranscriptionResult:
        model = self._get_model()
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=extension, delete=False) as tmp:
                tmp.write(audio_bytes)
                tmp_path = Path(tmp.name)

            audio_array = self._decode_audio_16k(tmp_path)
            duration = len(audio_array) / 16000.0
            if duration > float(self._max_duration_seconds):
                raise SpeechValidationError(
                    code="AUDIO_TOO_LONG",
                    message=(
                        f"Audio exceeds the maximum duration of "
                        f"{self._max_duration_seconds} seconds."
                    ),
                    status_code=413,
                )

            segments, info = model.transcribe(
                audio_array,
                beam_size=1,
                vad_filter=True,
            )
            transcript = " ".join(
                segment.text.strip() for segment in segments if segment.text.strip()
            ).strip()
            language = getattr(info, "language", None)
            rounded_duration = round(duration, 2)

            return TranscriptionResult(
                transcript=transcript,
                provider="faster-whisper",
                model=self._model_name,
                language=str(language) if language else None,
                duration_seconds=rounded_duration,
            )
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

    async def transcribe(
        self,
        audio_bytes: bytes,
        extension: str,
    ) -> TranscriptionResult:
        return await asyncio.to_thread(self._transcribe_sync, audio_bytes, extension)


class EdgeTTSProvider:
    """Neural MP3 text-to-speech adapter powered by edge-tts."""

    media_type = "audio/mpeg"

    def __init__(self, *, voice: str, max_chars: int = 2000) -> None:
        self._voice = voice
        self._max_chars = max_chars

    async def synthesize(self, text: str) -> bytes:
        spoken_text = strip_markdown_for_speech(text, max_chars=self._max_chars)
        if not spoken_text:
            raise SpeechValidationError(
                code="EMPTY_TEXT",
                message="No readable text available to synthesize.",
            )

        try:
            import edge_tts
        except ImportError as exc:
            raise ProviderConfigurationError(
                code="TTS_NOT_INSTALLED",
                message="edge-tts is not installed. Run: uv add edge-tts",
            ) from exc

        communicate = edge_tts.Communicate(text=spoken_text, voice=self._voice)
        audio_chunks = bytearray()
        async for chunk in communicate.stream():
            if chunk.get("type") == "audio":
                data = chunk.get("data")
                if data:
                    audio_chunks.extend(data)

        if not audio_chunks:
            raise RuntimeError("TTS provider returned empty audio.")
        return bytes(audio_chunks)


@lru_cache
def get_stt_provider() -> STTProvider:
    """Return a cached local faster-whisper provider instance."""
    settings = get_settings()
    return FasterWhisperSTTProvider(
        model_name=settings.stt_model,
        device=settings.stt_device,
        compute_type=settings.stt_compute_type,
        max_duration_seconds=settings.max_audio_duration_seconds,
    )


@lru_cache
def get_tts_provider() -> TTSProvider:
    """Return a cached edge-tts provider instance."""
    settings = get_settings()
    return EdgeTTSProvider(
        voice=settings.tts_voice,
        max_chars=settings.tts_max_chars,
    )
