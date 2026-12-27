import uuid

from pydantic import BaseModel


class TranscribeResponse(BaseModel):
    transcript: str
    provider: str
    model: str
    language: str | None = None
    duration_seconds: float | None = None


class SynthesizeRequest(BaseModel):
    message_id: uuid.UUID
