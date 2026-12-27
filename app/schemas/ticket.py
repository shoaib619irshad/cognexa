import uuid
from datetime import datetime
from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from app.models.enums import TicketStatus


def _strip_text(value: str) -> str:
    return value.strip()


StrippedText = Annotated[str, AfterValidator(_strip_text)]


class CreateTicketArgs(BaseModel):
    """Strict schema for the controlled create_ticket tool."""

    title: StrippedText = Field(min_length=3, max_length=200)
    description: StrippedText = Field(min_length=5, max_length=2000)


class TicketResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    workspace_id: uuid.UUID
    created_by: uuid.UUID | None = None
    title: str
    description: str
    status: TicketStatus
    created_at: datetime
    updated_at: datetime


class TicketStatusUpdateRequest(BaseModel):
    status: TicketStatus


class TicketListResponse(BaseModel):
    items: list[TicketResponse]
    total: int
