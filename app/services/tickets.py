import uuid

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Ticket, TicketStatus, User, UserRole
from app.schemas.ticket import CreateTicketArgs


async def get_authorized_ticket(
    db: AsyncSession,
    *,
    ticket_id: uuid.UUID,
    user: User,
) -> Ticket | None:
    """Return a ticket only if the user is authorized to view it."""
    stmt = select(Ticket).where(
        Ticket.id == ticket_id,
        Ticket.workspace_id == user.workspace_id,
    )
    if user.role != UserRole.ADMIN.value:
        stmt = stmt.where(Ticket.created_by == user.id)

    result = await db.execute(stmt)
    return result.scalar_one_or_none()


async def list_authorized_tickets(
    db: AsyncSession,
    *,
    user: User,
) -> list[Ticket]:
    """List workspace tickets visible to the user (own for employees, all for admins)."""
    stmt = select(Ticket).where(Ticket.workspace_id == user.workspace_id)
    if user.role != UserRole.ADMIN.value:
        stmt = stmt.where(Ticket.created_by == user.id)
    stmt = stmt.order_by(Ticket.created_at.desc())

    result = await db.execute(stmt)
    return list(result.scalars().all())


async def create_ticket_idempotent(
    db: AsyncSession,
    *,
    workspace_id: uuid.UUID,
    created_by: uuid.UUID,
    args: CreateTicketArgs,
    idempotency_key: str,
) -> tuple[Ticket, bool]:
    """Create a support ticket once per idempotency_key.

    Returns (ticket, created) where created is False if a matching ticket already existed.
    Does not commit so callers can combine it with agent_actions updates atomically.
    """
    existing_result = await db.execute(
        select(Ticket).where(Ticket.idempotency_key == idempotency_key)
    )
    existing = existing_result.scalar_one_or_none()
    if existing is not None:
        return existing, False

    ticket = Ticket(
        workspace_id=workspace_id,
        created_by=created_by,
        title=args.title,
        description=args.description,
        status=TicketStatus.OPEN.value,
        idempotency_key=idempotency_key,
    )
    db.add(ticket)

    try:
        # Flush inside a savepoint so a concurrent unique violation only rolls back this insert.
        async with db.begin_nested():
            await db.flush()
    except IntegrityError:
        retry_result = await db.execute(
            select(Ticket).where(Ticket.idempotency_key == idempotency_key)
        )
        existing_after_race = retry_result.scalar_one_or_none()
        if existing_after_race is not None:
            return existing_after_race, False
        raise

    return ticket, True
