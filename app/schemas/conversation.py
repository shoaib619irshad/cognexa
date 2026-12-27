import uuid
from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from app.models.enums import ActionApprovalStatus, AgentToolName, MessageRole
from app.schemas.ticket import TicketResponse


def _non_blank(value: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("Content cannot be blank.")
    return cleaned


NonBlankText = Annotated[str, AfterValidator(_non_blank)]


class ConversationCreateRequest(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=200)


class ConversationResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    user_id: uuid.UUID
    workspace_id: uuid.UUID
    title: str
    created_at: datetime
    updated_at: datetime


class ConversationListResponse(BaseModel):
    items: list[ConversationResponse]
    total: int


class CitedSourceResponse(BaseModel):
    source_label: str
    vector_id: str
    document_id: str
    filename: str
    page_number: int | None = None
    score: float
    snippet: str


class PendingActionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    conversation_id: uuid.UUID
    tool_name: AgentToolName
    validated_args: dict[str, Any]
    approval_status: ActionApprovalStatus
    ticket_id: uuid.UUID | None = None
    outcome: dict[str, Any] | None = None
    created_at: datetime
    updated_at: datetime


class ActionConfirmRequest(BaseModel):
    decision: Literal["approve", "reject"]


class ActionConfirmResponse(BaseModel):
    action: PendingActionResponse
    ticket: TicketResponse | None = None
    assistant_message: "MessageResponse"


class MessageCreateRequest(BaseModel):
    content: NonBlankText = Field(max_length=4000)


class MessageResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    conversation_id: uuid.UUID
    role: MessageRole
    content: str
    cited_sources: list[CitedSourceResponse] | None = None
    created_at: datetime


class MessageListResponse(BaseModel):
    items: list[MessageResponse]
    total: int


class ChatTurnResponse(BaseModel):
    conversation: ConversationResponse
    user_message: MessageResponse
    assistant_message: MessageResponse
    intent: str | None = None
    pending_action: PendingActionResponse | None = None
