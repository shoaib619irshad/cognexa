import logging
import time
from collections.abc import Callable
from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    Response,
    UploadFile,
    status,
)
from sqlalchemy import select

from app.api.deps import CurrentUser, DbSession
from app.models import Conversation, Message, MessageRole
from app.schemas.speech import SynthesizeRequest, TranscribeResponse
from app.services.embeddings import ProviderConfigurationError
from app.services.speech import (
    STTProvider,
    SpeechValidationError,
    TTSProvider,
    get_stt_provider,
    get_tts_provider,
    validate_audio_upload,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/speech", tags=["speech"])


def get_stt_provider_factory() -> Callable[[], STTProvider]:
    return get_stt_provider


def get_tts_provider_factory() -> Callable[[], TTSProvider]:
    return get_tts_provider


STTFactory = Annotated[Callable[[], STTProvider], Depends(get_stt_provider_factory)]
TTSFactory = Annotated[Callable[[], TTSProvider], Depends(get_tts_provider_factory)]


@router.post("/transcribe", response_model=TranscribeResponse)
async def transcribe_audio(
    current_user: CurrentUser,
    stt_factory: STTFactory,
    file: UploadFile = File(...),
) -> TranscribeResponse:
    """Transcribe a recorded audio clip into editable text."""
    started = time.perf_counter()
    content = await file.read()
    try:
        extension, audio_bytes = validate_audio_upload(file.filename, content)
    except SpeechValidationError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail=exc.message,
        ) from None

    try:
        result = await stt_factory().transcribe(audio_bytes, extension)
    except SpeechValidationError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail=exc.message,
        ) from None
    except ProviderConfigurationError as exc:
        logger.warning(
            "speech_transcribe outcome=config_error workspace_id=%s code=%s",
            current_user.workspace_id,
            exc.code,
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=exc.message,
        ) from None
    except Exception as exc:
        logger.warning(
            "speech_transcribe outcome=provider_error workspace_id=%s error=%s",
            current_user.workspace_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Audio transcription failed. You can still type your message.",
        ) from None

    latency_ms = int((time.perf_counter() - started) * 1000)
    logger.info(
        "speech_transcribe outcome=ok workspace_id=%s provider=%s duration=%s latency_ms=%d",
        current_user.workspace_id,
        result.provider,
        result.duration_seconds,
        latency_ms,
    )
    return TranscribeResponse(
        transcript=result.transcript,
        provider=result.provider,
        model=result.model,
        language=result.language,
        duration_seconds=result.duration_seconds,
    )


@router.post("/synthesize")
async def synthesize_speech(
    payload: SynthesizeRequest,
    current_user: CurrentUser,
    db: DbSession,
    tts_factory: TTSFactory,
) -> Response:
    """Generate MP3 audio playback for an authorized assistant message."""
    started = time.perf_counter()
    stmt = (
        select(Message)
        .join(Conversation, Message.conversation_id == Conversation.id)
        .where(
            Message.id == payload.message_id,
            Conversation.user_id == current_user.id,
            Conversation.workspace_id == current_user.workspace_id,
        )
    )
    result = await db.execute(stmt)
    message = result.scalar_one_or_none()
    if message is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Message not found",
        )

    if message.role != MessageRole.ASSISTANT.value:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only assistant messages can be synthesized.",
        )

    try:
        provider = tts_factory()
        audio_bytes = await provider.synthesize(message.content)
    except SpeechValidationError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail=exc.message,
        ) from None
    except ProviderConfigurationError as exc:
        logger.warning(
            "speech_synthesize outcome=config_error workspace_id=%s code=%s",
            current_user.workspace_id,
            exc.code,
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=exc.message,
        ) from None
    except Exception as exc:
        logger.warning(
            "speech_synthesize outcome=provider_error workspace_id=%s error=%s",
            current_user.workspace_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Speech synthesis failed. Text response remains available.",
        ) from None

    latency_ms = int((time.perf_counter() - started) * 1000)
    logger.info(
        "speech_synthesize outcome=ok workspace_id=%s bytes=%d latency_ms=%d",
        current_user.workspace_id,
        len(audio_bytes),
        latency_ms,
    )
    return Response(
        content=audio_bytes,
        media_type=provider.media_type,
        headers={"Cache-Control": "no-store"},
    )
