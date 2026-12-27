import os
import uuid
from collections.abc import AsyncGenerator
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient
from langchain_core.messages import BaseMessage

os.environ.setdefault(
    "DATABASE_URL",
    "postgresql+asyncpg://postgres:postgres@localhost:5432/cognexa",
)
os.environ.setdefault("SECRET_KEY", "test-secret-key-at-least-32-bytes-long")

from app.api.conversations import (  # noqa: E402
    get_embedding_provider_factory,
    get_llm_provider_factory,
    get_vector_store_factory,
)
from app.core.security import create_access_token, hash_password  # noqa: E402
from app.db.session import get_db  # noqa: E402
from app.main import app  # noqa: E402
from app.models import (  # noqa: E402
    ActionApprovalStatus,
    AgentAction,
    Conversation,
    Message,
    Ticket,
    TicketStatus,
    User,
    UserRole,
)
from app.schemas.ticket import CreateTicketArgs  # noqa: E402
from app.services.llm import GroundedAnswer, IntentClassification  # noqa: E402
from app.services.tickets import create_ticket_idempotent  # noqa: E402
from app.services.vector_store import SearchMatch  # noqa: E402


class _FakeScalars:
    def __init__(self, items: list[Any]) -> None:
        self._items = items

    def all(self) -> list[Any]:
        return list(self._items)


class _FakeResult:
    def __init__(self, items: list[Any] | None = None) -> None:
        self._items = items or []

    def scalar_one_or_none(self) -> Any:
        return self._items[0] if self._items else None

    def scalars(self) -> _FakeScalars:
        return _FakeScalars(self._items)


class _NoopNested:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *_args: object) -> None:
        return None


class _FakeStore:
    def __init__(
        self,
        users: list[User] | None = None,
        tickets: list[Ticket] | None = None,
    ) -> None:
        self.users: dict[uuid.UUID, User] = {u.id: u for u in (users or [])}
        self.conversations: dict[uuid.UUID, Conversation] = {}
        self.messages: dict[uuid.UUID, Message] = {}
        self.tickets: dict[uuid.UUID, Ticket] = {t.id: t for t in (tickets or [])}
        self.actions: dict[uuid.UUID, AgentAction] = {}
        self._seq = 0

    def next_time(self) -> datetime:
        self._seq += 1
        return datetime.now(UTC) + timedelta(milliseconds=self._seq)


class _FakeAsyncSession:
    def __init__(self, store: _FakeStore) -> None:
        self.store = store
        self._pending: list[Any] = []

    def add(self, obj: Any) -> None:
        self._pending.append(obj)

    def begin_nested(self) -> _NoopNested:
        return _NoopNested()

    def _assign_and_store(self, obj: Any) -> None:
        now = self.store.next_time()
        if getattr(obj, "id", None) is None:
            obj.id = uuid.uuid4()
        if getattr(obj, "created_at", None) is None:
            obj.created_at = now
        if isinstance(obj, Conversation):
            if getattr(obj, "updated_at", None) is None:
                obj.updated_at = now
            self.store.conversations[obj.id] = obj
        elif isinstance(obj, Message):
            self.store.messages[obj.id] = obj
        elif isinstance(obj, Ticket):
            if getattr(obj, "updated_at", None) is None:
                obj.updated_at = now
            self.store.tickets[obj.id] = obj
        elif isinstance(obj, AgentAction):
            if getattr(obj, "updated_at", None) is None:
                obj.updated_at = now
            self.store.actions[obj.id] = obj
        elif isinstance(obj, User):
            self.store.users[obj.id] = obj

    async def flush(self) -> None:
        for obj in list(self._pending):
            self._assign_and_store(obj)

    async def commit(self) -> None:
        for obj in self._pending:
            self._assign_and_store(obj)
        self._pending.clear()

    async def refresh(self, _obj: Any) -> None:
        return None

    async def execute(self, stmt: Any) -> _FakeResult:
        sql = str(stmt)
        params = stmt.compile().params
        entity = stmt.column_descriptions[0]["entity"]

        if entity is User:
            user = self.store.users.get(params.get("id_1"))
            return _FakeResult([user] if user else [])

        if entity is Conversation:
            items = list(self.store.conversations.values())
            if "id_1" in params:
                items = [c for c in items if c.id == params["id_1"]]
            if "user_id_1" in params:
                items = [c for c in items if c.user_id == params["user_id_1"]]
            if "workspace_id_1" in params:
                items = [c for c in items if c.workspace_id == params["workspace_id_1"]]
            return _FakeResult(items)

        if entity is Message:
            conv_id = params.get("conversation_id_1")
            items = [
                m for m in self.store.messages.values() if m.conversation_id == conv_id
            ]
            items.sort(key=lambda m: m.created_at, reverse="DESC" in sql.upper())
            limit = params.get("param_1")
            if isinstance(limit, int):
                items = items[:limit]
            return _FakeResult(items)

        if entity is Ticket:
            items = list(self.store.tickets.values())
            if "id_1" in params:
                items = [t for t in items if t.id == params["id_1"]]
            if "workspace_id_1" in params:
                items = [t for t in items if t.workspace_id == params["workspace_id_1"]]
            if "created_by_1" in params:
                items = [t for t in items if t.created_by == params["created_by_1"]]
            if "idempotency_key_1" in params:
                items = [
                    t
                    for t in items
                    if t.idempotency_key == params["idempotency_key_1"]
                ]
            items.sort(key=lambda t: t.created_at, reverse=True)
            return _FakeResult(items)

        if entity is AgentAction:
            items = list(self.store.actions.values())
            if "id_1" in params:
                items = [a for a in items if a.id == params["id_1"]]
            if "conversation_id_1" in params:
                items = [
                    a for a in items if a.conversation_id == params["conversation_id_1"]
                ]
            if "requested_by_1" in params:
                items = [
                    a for a in items if a.requested_by == params["requested_by_1"]
                ]
            return _FakeResult(items)

        return _FakeResult([])


class _FakeEmbedder:
    model_name = "fake-embed"

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2] for _ in texts]

    async def embed_query(self, _text: str) -> list[float]:
        return [0.1, 0.2]


class _FakeVectorStore:
    def __init__(self, matches: list[SearchMatch] | None = None) -> None:
        self.matches = matches or []

    async def upsert(self, namespace: str, vectors: list[Any]) -> None:
        return None

    async def delete_ids(self, namespace: str, vector_ids: list[str]) -> None:
        return None

    async def query(
        self,
        namespace: str,
        vector: list[float],
        top_k: int = 5,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[SearchMatch]:
        return self.matches[:top_k]


class _ScriptedLLM:
    model_name = "fake-llm"

    def __init__(
        self,
        classification: IntentClassification,
        grounded: GroundedAnswer | None = None,
    ) -> None:
        self.classification = classification
        self.grounded = grounded or GroundedAnswer(
            answer="Laptops damaged in normal use are replaced within 5 business days.",
            has_sufficient_evidence=True,
            cited_source_ids=["S1"],
        )

    async def classify_intent(
        self,
        _messages: list[BaseMessage],
    ) -> IntentClassification:
        return self.classification

    async def generate_grounded_answer(
        self,
        _messages: list[BaseMessage],
    ) -> GroundedAnswer:
        return self.grounded


def _make_user(workspace_id: uuid.UUID, role: UserRole) -> User:
    return User(
        id=uuid.uuid4(),
        email=f"{role.value}-{uuid.uuid4().hex[:6]}@cognexa.local",
        password_hash=hash_password("secret1"),
        role=role.value,
        workspace_id=workspace_id,
        created_at=datetime.now(UTC),
    )


def _make_ticket(
    workspace_id: uuid.UUID,
    created_by: uuid.UUID,
    title: str = "Broken laptop screen",
) -> Ticket:
    now = datetime.now(UTC)
    return Ticket(
        id=uuid.uuid4(),
        workspace_id=workspace_id,
        created_by=created_by,
        title=title,
        description="Screen cracked during commute.",
        status=TicketStatus.OPEN.value,
        idempotency_key=f"seed:{uuid.uuid4()}",
        created_at=now,
        updated_at=now,
    )


def _policy_match() -> SearchMatch:
    return SearchMatch(
        id="doc-policy:0",
        score=0.91,
        metadata={
            "document_id": "doc-policy",
            "filename": "equipment_policy.pdf",
            "page_number": 3,
            "text": "Damaged laptops are replaced within 5 business days after IT approval.",
        },
    )


def _override_deps(
    store: _FakeStore,
    llm: _ScriptedLLM,
    matches: list[SearchMatch] | None = None,
) -> None:
    async def _db_gen() -> AsyncGenerator[_FakeAsyncSession, None]:
        yield _FakeAsyncSession(store)

    app.dependency_overrides[get_db] = _db_gen
    app.dependency_overrides[get_embedding_provider_factory] = lambda: (
        lambda: _FakeEmbedder()
    )
    app.dependency_overrides[get_vector_store_factory] = lambda: (
        lambda: _FakeVectorStore(matches)
    )
    app.dependency_overrides[get_llm_provider_factory] = lambda: (lambda: llm)


@pytest.mark.asyncio
async def test_mixed_request_returns_policy_citations_and_pending_action() -> None:
    ws_id = uuid.uuid4()
    alice = _make_user(ws_id, UserRole.EMPLOYEE)
    store = _FakeStore(users=[alice])
    llm = _ScriptedLLM(
        IntentClassification(
            intent="mixed",
            has_enough_ticket_details=True,
            ticket_title="Damaged laptop replacement",
            ticket_description="Employee reports a damaged work laptop and requests replacement.",
        )
    )
    _override_deps(store, llm, matches=[_policy_match()])
    headers = {"Authorization": f"Bearer {create_access_token(alice.id)}"}

    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            conv_id = (await client.post("/conversations", headers=headers)).json()["id"]
            res = await client.post(
                f"/conversations/{conv_id}/messages",
                headers=headers,
                json={
                    "content": (
                        "What is our equipment replacement policy, and can you create "
                        "a request for my damaged laptop?"
                    )
                },
            )
    finally:
        app.dependency_overrides.clear()

    assert res.status_code == 201
    body = res.json()
    assert body["intent"] == "mixed"
    assert "replaced within 5 business days" in body["assistant_message"]["content"]
    assert body["assistant_message"]["cited_sources"][0]["filename"] == "equipment_policy.pdf"
    assert body["pending_action"] is not None
    assert body["pending_action"]["tool_name"] == "create_ticket"
    assert body["pending_action"]["approval_status"] == "pending"
    # No ticket created before explicit confirmation!
    assert len(store.tickets) == 0


@pytest.mark.asyncio
async def test_create_ticket_missing_details_does_not_prepare_action() -> None:
    ws_id = uuid.uuid4()
    alice = _make_user(ws_id, UserRole.EMPLOYEE)
    store = _FakeStore(users=[alice])
    llm = _ScriptedLLM(
        IntentClassification(
            intent="create_ticket",
            has_enough_ticket_details=False,
            ticket_title="Laptop issue",
            ticket_description="User wants to create a ticket for their laptop.",
        )
    )
    _override_deps(store, llm)
    headers = {"Authorization": f"Bearer {create_access_token(alice.id)}"}

    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            conv_id = (await client.post("/conversations", headers=headers)).json()["id"]
            res = await client.post(
                f"/conversations/{conv_id}/messages",
                headers=headers,
                json={"content": "Create a ticket for my laptop"},
            )
    finally:
        app.dependency_overrides.clear()

    assert res.status_code == 201
    body = res.json()
    assert body["pending_action"] is None
    assert "description" in body["assistant_message"]["content"].lower()
    assert len(store.actions) == 0
    assert len(store.tickets) == 0


@pytest.mark.asyncio
async def test_confirm_approve_reject_duplicate_and_cross_user_guards() -> None:
    ws_id = uuid.uuid4()
    alice = _make_user(ws_id, UserRole.EMPLOYEE)
    bob = _make_user(ws_id, UserRole.EMPLOYEE)
    admin = _make_user(ws_id, UserRole.ADMIN)
    store = _FakeStore(users=[alice, bob, admin])
    llm = _ScriptedLLM(
        IntentClassification(
            intent="create_ticket",
            has_enough_ticket_details=True,
            ticket_title="VPN connection fails",
            ticket_description="Cannot connect to corporate VPN from home network.",
        )
    )
    _override_deps(store, llm)

    alice_h = {"Authorization": f"Bearer {create_access_token(alice.id)}"}
    bob_h = {"Authorization": f"Bearer {create_access_token(bob.id)}"}
    admin_h = {"Authorization": f"Bearer {create_access_token(admin.id)}"}

    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            conv_id = (await client.post("/conversations", headers=alice_h)).json()["id"]

            # 1. Create action & REJECT -> zero tickets
            turn_reject = await client.post(
                f"/conversations/{conv_id}/messages",
                headers=alice_h,
                json={"content": "Open a ticket for VPN failure"},
            )
            reject_action_id = turn_reject.json()["pending_action"]["id"]
            reject_res = await client.post(
                f"/conversations/{conv_id}/actions/{reject_action_id}/confirm",
                headers=alice_h,
                json={"decision": "reject"},
            )
            assert reject_res.status_code == 200
            assert reject_res.json()["action"]["approval_status"] == ActionApprovalStatus.REJECTED.value
            assert reject_res.json()["ticket"] is None
            assert len(store.tickets) == 0

            # 2. Create action -> other employee & admin CANNOT approve it (404)
            turn_approve = await client.post(
                f"/conversations/{conv_id}/messages",
                headers=alice_h,
                json={"content": "Open another ticket for VPN failure"},
            )
            approve_action_id = turn_approve.json()["pending_action"]["id"]
            assert (
                await client.post(
                    f"/conversations/{conv_id}/actions/{approve_action_id}/confirm",
                    headers=bob_h,
                    json={"decision": "approve"},
                )
            ).status_code == 404
            assert (
                await client.post(
                    f"/conversations/{conv_id}/actions/{approve_action_id}/confirm",
                    headers=admin_h,
                    json={"decision": "approve"},
                )
            ).status_code == 404
            assert len(store.tickets) == 0

            # 3. Owner APPROVES -> creates exactly 1 ticket
            approve_res = await client.post(
                f"/conversations/{conv_id}/actions/{approve_action_id}/confirm",
                headers=alice_h,
                json={"decision": "approve"},
            )
            assert approve_res.status_code == 200
            assert approve_res.json()["action"]["approval_status"] == ActionApprovalStatus.EXECUTED.value
            assert approve_res.json()["ticket"]["title"] == "VPN connection fails"
            assert len(store.tickets) == 1

            # 4. Duplicate APPROVE -> 409 Conflict, still exactly 1 ticket
            dup_res = await client.post(
                f"/conversations/{conv_id}/actions/{approve_action_id}/confirm",
                headers=alice_h,
                json={"decision": "approve"},
            )
            assert dup_res.status_code == 409
            assert len(store.tickets) == 1
    finally:
        app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_ticket_lookup_authorization_and_unsupported_route() -> None:
    ws_a = uuid.uuid4()
    ws_b = uuid.uuid4()
    alice = _make_user(ws_a, UserRole.EMPLOYEE)
    bob = _make_user(ws_a, UserRole.EMPLOYEE)
    admin_a = _make_user(ws_a, UserRole.ADMIN)
    admin_b = _make_user(ws_b, UserRole.ADMIN)
    alice_ticket = _make_ticket(ws_a, alice.id)
    store = _FakeStore(users=[alice, bob, admin_a, admin_b], tickets=[alice_ticket])

    alice_h = {"Authorization": f"Bearer {create_access_token(alice.id)}"}
    bob_h = {"Authorization": f"Bearer {create_access_token(bob.id)}"}
    admin_a_h = {"Authorization": f"Bearer {create_access_token(admin_a.id)}"}
    admin_b_h = {"Authorization": f"Bearer {create_access_token(admin_b.id)}"}

    # Test authorized vs unauthorized agent ticket lookup
    llm_lookup = _ScriptedLLM(
        IntentClassification(intent="ticket_lookup", ticket_id=str(alice_ticket.id))
    )
    _override_deps(store, llm_lookup)
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            # Alice sees her ticket via chat
            alice_conv = (await client.post("/conversations", headers=alice_h)).json()["id"]
            a_turn = await client.post(
                f"/conversations/{alice_conv}/messages",
                headers=alice_h,
                json={"content": f"Check status of {alice_ticket.id}"},
            )
            assert str(alice_ticket.id) in a_turn.json()["assistant_message"]["content"]

            # Bob cannot see Alice's ticket via chat
            bob_conv = (await client.post("/conversations", headers=bob_h)).json()["id"]
            b_turn = await client.post(
                f"/conversations/{bob_conv}/messages",
                headers=bob_h,
                json={"content": f"Check status of {alice_ticket.id}"},
            )
            assert "do not have permission" in b_turn.json()["assistant_message"]["content"].lower()

            # REST /tickets authorization checks
            assert (await client.get(f"/tickets/{alice_ticket.id}", headers=alice_h)).status_code == 200
            assert (await client.get(f"/tickets/{alice_ticket.id}", headers=bob_h)).status_code == 404
            assert (await client.get(f"/tickets/{alice_ticket.id}", headers=admin_a_h)).status_code == 200
            assert (await client.get(f"/tickets/{alice_ticket.id}", headers=admin_b_h)).status_code == 404
            assert (await client.get("/tickets", headers=bob_h)).json()["total"] == 0
            assert (await client.get("/tickets", headers=admin_a_h)).json()["total"] == 1
    finally:
        app.dependency_overrides.clear()

    # Greeting intent returns friendly direct reply without touching Pinecone
    llm_greeting = _ScriptedLLM(
        IntentClassification(
            intent="greeting",
            greeting_reply="Hi! I'm Cognexa. How can I help you with policies or tickets today?",
        )
    )
    _override_deps(store, llm_greeting)
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            conv_id = (await client.post("/conversations", headers=alice_h)).json()["id"]
            res = await client.post(
                f"/conversations/{conv_id}/messages",
                headers=alice_h,
                json={"content": "Hello! What can you do?"},
            )
            assert res.status_code == 201
            assert res.json()["intent"] == "greeting"
            assert "cognexa" in res.json()["assistant_message"]["content"].lower()
            assert res.json()["pending_action"] is None
    finally:
        app.dependency_overrides.clear()

    # Unsupported intent returns capability explanation
    llm_unsupported = _ScriptedLLM(IntentClassification(intent="unsupported"))
    _override_deps(store, llm_unsupported)
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            conv_id = (await client.post("/conversations", headers=alice_h)).json()["id"]
            res = await client.post(
                f"/conversations/{conv_id}/messages",
                headers=alice_h,
                json={"content": "Send an email to the CEO and refund my invoice"},
            )
            assert res.json()["intent"] == "unsupported"
            assert "cannot perform that request" in res.json()["assistant_message"]["content"].lower()
    finally:
        app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_update_pending_action_before_confirm() -> None:
    ws_id = uuid.uuid4()
    alice = _make_user(ws_id, UserRole.EMPLOYEE)
    bob = _make_user(ws_id, UserRole.EMPLOYEE)
    store = _FakeStore(users=[alice, bob])
    llm = _ScriptedLLM(
        IntentClassification(
            intent="create_ticket",
            has_enough_ticket_details=True,
            ticket_title="Keyboard issue",
            ticket_description="Initial description for keyboard.",
        )
    )
    _override_deps(store, llm)
    alice_h = {"Authorization": f"Bearer {create_access_token(alice.id)}"}
    bob_h = {"Authorization": f"Bearer {create_access_token(bob.id)}"}

    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            conv_id = (await client.post("/conversations", headers=alice_h)).json()["id"]
            turn = await client.post(
                f"/conversations/{conv_id}/messages",
                headers=alice_h,
                json={"content": "Keyboard broken"},
            )
            action_id = turn.json()["pending_action"]["id"]

            # Invalid short title -> 422
            bad = await client.patch(
                f"/conversations/{conv_id}/actions/{action_id}",
                headers=alice_h,
                json={"title": "Hi", "description": "Valid enough description."},
            )
            assert bad.status_code == 422

            # Other user cannot edit -> 404
            forbidden = await client.patch(
                f"/conversations/{conv_id}/actions/{action_id}",
                headers=bob_h,
                json={"title": "Hijacked title", "description": "Not allowed to edit."},
            )
            assert forbidden.status_code == 404

            # Owner edits pending action -> 200
            edited = await client.patch(
                f"/conversations/{conv_id}/actions/{action_id}",
                headers=alice_h,
                json={
                    "title": "External keyboard disconnected",
                    "description": "USB keyboard stops responding after laptop sleep.",
                },
            )
            assert edited.status_code == 200
            assert edited.json()["validated_args"]["title"] == "External keyboard disconnected"

            # Confirm uses the edited args
            approved = await client.post(
                f"/conversations/{conv_id}/actions/{action_id}/confirm",
                headers=alice_h,
                json={"decision": "approve"},
            )
            assert approved.status_code == 200
            assert approved.json()["ticket"]["title"] == "External keyboard disconnected"
            assert (
                approved.json()["ticket"]["description"]
                == "USB keyboard stops responding after laptop sleep."
            )

            # Cannot edit after execution -> 409
            after = await client.patch(
                f"/conversations/{conv_id}/actions/{action_id}",
                headers=alice_h,
                json={"title": "Too late edit", "description": "Already executed action."},
            )
            assert after.status_code == 409
    finally:
        app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_admin_can_update_ticket_status_only() -> None:
    ws_a = uuid.uuid4()
    ws_b = uuid.uuid4()
    alice = _make_user(ws_a, UserRole.EMPLOYEE)
    admin_a = _make_user(ws_a, UserRole.ADMIN)
    admin_b = _make_user(ws_b, UserRole.ADMIN)
    ticket = _make_ticket(ws_a, alice.id, title="Monitor flickering")
    store = _FakeStore(users=[alice, admin_a, admin_b], tickets=[ticket])
    _override_deps(store, _ScriptedLLM(IntentClassification(intent="unsupported")))

    alice_h = {"Authorization": f"Bearer {create_access_token(alice.id)}"}
    admin_a_h = {"Authorization": f"Bearer {create_access_token(admin_a.id)}"}
    admin_b_h = {"Authorization": f"Bearer {create_access_token(admin_b.id)}"}

    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            # Employee denied -> 403
            emp_res = await client.patch(
                f"/tickets/{ticket.id}/status",
                headers=alice_h,
                json={"status": "in_progress"},
            )
            # Cross-workspace admin denied -> 404
            other_ws_res = await client.patch(
                f"/tickets/{ticket.id}/status",
                headers=admin_b_h,
                json={"status": "resolved"},
            )
            # Invalid status rejected -> 422
            bad_res = await client.patch(
                f"/tickets/{ticket.id}/status",
                headers=admin_a_h,
                json={"status": "deleted"},
            )
            # Same-workspace admin updates status -> 200
            ok_res = await client.patch(
                f"/tickets/{ticket.id}/status",
                headers=admin_a_h,
                json={"status": "in_progress"},
            )
    finally:
        app.dependency_overrides.clear()

    assert emp_res.status_code == 403
    assert other_ws_res.status_code == 404
    assert bad_res.status_code == 422
    assert ok_res.status_code == 200
    assert ok_res.json()["status"] == "in_progress"
    assert store.tickets[ticket.id].status == "in_progress"


@pytest.mark.asyncio
async def test_list_and_count_tickets_respects_role_and_status_filter() -> None:
    ws_a = uuid.uuid4()
    ws_b = uuid.uuid4()
    alice = _make_user(ws_a, UserRole.EMPLOYEE)
    bob = _make_user(ws_a, UserRole.EMPLOYEE)
    admin_a = _make_user(ws_a, UserRole.ADMIN)
    admin_b = _make_user(ws_b, UserRole.ADMIN)

    alice_open = _make_ticket(ws_a, alice.id, title="Alice open laptop")
    alice_closed = _make_ticket(ws_a, alice.id, title="Alice closed badge")
    alice_closed.status = TicketStatus.CLOSED.value
    bob_open = _make_ticket(ws_a, bob.id, title="Bob open VPN")
    other_ws_open = _make_ticket(ws_b, admin_b.id, title="Other workspace ticket")

    store = _FakeStore(
        users=[alice, bob, admin_a, admin_b],
        tickets=[alice_open, alice_closed, bob_open, other_ws_open],
    )
    llm = _ScriptedLLM(
        IntentClassification(
            intent="ticket_lookup",
            list_tickets=True,
            ticket_status_filter="open",
        )
    )
    _override_deps(store, llm)

    alice_h = {"Authorization": f"Bearer {create_access_token(alice.id)}"}
    admin_a_h = {"Authorization": f"Bearer {create_access_token(admin_a.id)}"}

    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            alice_conv = (await client.post("/conversations", headers=alice_h)).json()["id"]
            a_res = await client.post(
                f"/conversations/{alice_conv}/messages",
                headers=alice_h,
                json={"content": "How many open tickets do I have?"},
            )
            admin_conv = (await client.post("/conversations", headers=admin_a_h)).json()["id"]
            ad_res = await client.post(
                f"/conversations/{admin_conv}/messages",
                headers=admin_a_h,
                json={"content": "How many open tickets are there?"},
            )
    finally:
        app.dependency_overrides.clear()

    a_text = a_res.json()["assistant_message"]["content"]
    assert "**1** open support ticket" in a_text
    assert "Alice open laptop" in a_text
    assert "Alice closed badge" not in a_text
    assert "Bob open VPN" not in a_text

    ad_text = ad_res.json()["assistant_message"]["content"]
    assert "**2** open support tickets" in ad_text
    assert "Alice open laptop" in ad_text
    assert "Bob open VPN" in ad_text
    assert "Other workspace ticket" not in ad_text


@pytest.mark.asyncio
async def test_create_ticket_idempotent_prevents_duplicates() -> None:
    ws_id = uuid.uuid4()
    alice = _make_user(ws_id, UserRole.EMPLOYEE)
    store = _FakeStore(users=[alice])
    session = _FakeAsyncSession(store)
    args = CreateTicketArgs(title="Printer jam", description="Floor 2 printer is jammed.")

    first, created_first = await create_ticket_idempotent(
        session,  # type: ignore[arg-type]
        workspace_id=ws_id,
        created_by=alice.id,
        args=args,
        idempotency_key="action:unique-123",
    )
    second, created_second = await create_ticket_idempotent(
        session,  # type: ignore[arg-type]
        workspace_id=ws_id,
        created_by=alice.id,
        args=args,
        idempotency_key="action:unique-123",
    )

    assert created_first is True
    assert created_second is False
    assert first.id == second.id
    assert len(store.tickets) == 1
