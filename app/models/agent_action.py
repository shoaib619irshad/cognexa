from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

from sqlalchemy import JSON, ForeignKey, String, Uuid
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin
from app.models.enums import ActionApprovalStatus

if TYPE_CHECKING:
    from app.models.conversation import Conversation
    from app.models.ticket import Ticket
    from app.models.user import User


class AgentAction(TimestampMixin, Base):
    __tablename__ = "agent_actions"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        primary_key=True,
        default=uuid.uuid4,
    )
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        ForeignKey("conversations.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    requested_by: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    tool_name: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )
    validated_args: Mapped[dict[str, Any]] = mapped_column(
        JSON().with_variant(JSONB(), "postgresql"),
        nullable=False,
    )
    approval_status: Mapped[str] = mapped_column(
        String(32),
        index=True,
        default=ActionApprovalStatus.PENDING.value,
        server_default=ActionApprovalStatus.PENDING.value,
        nullable=False,
    )
    idempotency_key: Mapped[str] = mapped_column(
        String(128),
        unique=True,
        index=True,
        nullable=False,
    )
    ticket_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid,
        ForeignKey("tickets.id", ondelete="SET NULL"),
        nullable=True,
    )
    outcome: Mapped[dict[str, Any] | None] = mapped_column(
        JSON().with_variant(JSONB(), "postgresql"),
        nullable=True,
    )

    conversation: Mapped[Conversation] = relationship(back_populates="agent_actions")
    requester: Mapped[User] = relationship()
    ticket: Mapped[Ticket | None] = relationship()
