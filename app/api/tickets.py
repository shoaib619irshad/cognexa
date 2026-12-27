import uuid
from datetime import UTC, datetime

from fastapi import APIRouter, HTTPException, status

from app.api.deps import AdminUser, CurrentUser, DbSession
from app.schemas.ticket import (
    TicketListResponse,
    TicketResponse,
    TicketStatusUpdateRequest,
)
from app.services.tickets import get_authorized_ticket, list_authorized_tickets

router = APIRouter(prefix="/tickets", tags=["tickets"])


@router.get("", response_model=TicketListResponse)
async def list_tickets(
    current_user: CurrentUser,
    db: DbSession,
) -> TicketListResponse:
    """List support tickets authorized for the current user."""
    tickets = await list_authorized_tickets(db, user=current_user)
    items = [TicketResponse.model_validate(t) for t in tickets]
    return TicketListResponse(items=items, total=len(items))


@router.get("/{ticket_id}", response_model=TicketResponse)
async def get_ticket(
    ticket_id: uuid.UUID,
    current_user: CurrentUser,
    db: DbSession,
) -> TicketResponse:
    """Fetch a single support ticket if authorized for the current user."""
    ticket = await get_authorized_ticket(
        db,
        ticket_id=ticket_id,
        user=current_user,
    )
    if ticket is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Ticket not found",
        )
    return TicketResponse.model_validate(ticket)


@router.patch("/{ticket_id}/status", response_model=TicketResponse)
async def update_ticket_status(
    ticket_id: uuid.UUID,
    payload: TicketStatusUpdateRequest,
    admin_user: AdminUser,
    db: DbSession,
) -> TicketResponse:
    """Update a workspace ticket's lifecycle status (admin only)."""
    ticket = await get_authorized_ticket(
        db,
        ticket_id=ticket_id,
        user=admin_user,
    )
    if ticket is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Ticket not found",
        )
    ticket.status = payload.status.value
    ticket.updated_at = datetime.now(UTC)
    await db.commit()
    await db.refresh(ticket)
    return TicketResponse.model_validate(ticket)
