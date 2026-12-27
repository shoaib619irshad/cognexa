import asyncio

from sqlalchemy import select

from app.core.config import get_settings
from app.core.security import hash_password
from app.db.session import AsyncSessionLocal, engine
from app.models import User, UserRole, Workspace


async def seed() -> None:
    """Idempotently seed the demo workspace and initial admin user from .env."""
    settings = get_settings()

    if not settings.seed_admin_password:
        raise SystemExit(
            "SEED_ADMIN_PASSWORD must be set in .env before running the seed script."
        )

    admin_email = settings.seed_admin_email.strip().lower()
    workspace_name = settings.default_workspace_name.strip()

    try:
        async with AsyncSessionLocal() as session:
            workspace_result = await session.execute(
                select(Workspace).where(Workspace.name == workspace_name)
            )
            workspace = workspace_result.scalar_one_or_none()

            if workspace is None:
                workspace = Workspace(name=workspace_name)
                session.add(workspace)
                await session.flush()
                print(f"Created workspace: {workspace.name}")
            else:
                print(f"Workspace already exists: {workspace.name}")

            user_result = await session.execute(
                select(User).where(User.email == admin_email)
            )
            admin_user = user_result.scalar_one_or_none()

            if admin_user is None:
                admin_user = User(
                    email=admin_email,
                    password_hash=hash_password(settings.seed_admin_password),
                    role=UserRole.ADMIN.value,
                    workspace_id=workspace.id,
                )
                session.add(admin_user)
                print(f"Created admin user: {admin_email}")
            else:
                print(f"Admin user already exists: {admin_email}")

            await session.commit()
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(seed())
