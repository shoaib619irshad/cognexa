import logging
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import select

from app.api.deps import CurrentUser, DbSession
from app.core.config import get_settings
from app.models import Conversation, Message, MessageRole
from app.schemas.conversation import (
    ChatTurnResponse,
    ConversationCreateRequest,
    ConversationListResponse,
    ConversationResponse,
    MessageCreateRequest,
    MessageListResponse,
    MessageResponse,
)
from app.services.embeddings import (
    EmbeddingProvider,
    ProviderConfigurationError,
    get_embedding_provider,
)
from app.services.llm import LLMProvider, get_llm_provider
from app.services.rag import HistoryMessage, answer_question
from app.services.vector_store import VectorStore, get_vector_store

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/conversations", tags=["conversations"])

DEFAULT_CONVERSATION_TITLE = "New conversation"
_AUTO_TITLE_MAX_LEN = 60


def get_embedding_provider_factory() -> Callable[[], EmbeddingProvider]:
    return get_embedding_provider


def get_vector_store_factory() -> Callable[[], VectorStore]:
    return get_vector_store


def get_llm_provider_factory() -> Callable[[], LLMProvider]:
    return get_llm_provider


EmbeddingFactory = Annotated[
    Callable[[], EmbeddingProvider],
    Depends(get_embedding_provider_factory),
]
VectorStoreFactory = Annotated[
    Callable[[], VectorStore],
    Depends(get_vector_store_factory),
]
LLMFactory = Annotated[
    Callable[[], LLMProvider],
    Depends(get_llm_provider_factory),
]


def _build_auto_title(content: str) -> str:
    compact = " ".join(content.split())
    if len(compact) <= _AUTO_TITLE_MAX_LEN:
        return compact
    return compact[: _AUTO_TITLE_MAX_LEN - 3].rstrip() + "..."


async def _get_owned_conversation(
    db: DbSession,
    conversation_id: uuid.UUID,
    user_id: uuid.UUID,
    workspace_id: uuid.UUID,
) -> Conversation:
    result = await db.execute(
        select(Conversation).where(
            Conversation.id == conversation_id,
            Conversation.user_id == user_id,
            Conversation.workspace_id == workspace_id,
        )
    )
    conversation = result.scalar_one_or_none()
    if conversation is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found",
        )
    return conversation


@router.post(
    "",
    response_model=ConversationResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_conversation(
    current_user: CurrentUser,
    db: DbSession,
    payload: ConversationCreateRequest | None = None,
) -> ConversationResponse:
    """Create a new conversation thread scoped to the authenticated user."""
    raw_title = payload.title.strip() if payload and payload.title else None
    conversation = Conversation(
        user_id=current_user.id,
        workspace_id=current_user.workspace_id,
        title=raw_title or DEFAULT_CONVERSATION_TITLE,
    )
    db.add(conversation)
    await db.commit()
    await db.refresh(conversation)
    return ConversationResponse.model_validate(conversation)


@router.get("", response_model=ConversationListResponse)
async def list_conversations(
    current_user: CurrentUser,
    db: DbSession,
) -> ConversationListResponse:
    """List conversation threads owned by the authenticated user."""
    result = await db.execute(
        select(Conversation)
        .where(
            Conversation.user_id == current_user.id,
            Conversation.workspace_id == current_user.workspace_id,
        )
        .order_by(Conversation.updated_at.desc())
    )
    items = [ConversationResponse.model_validate(c) for c in result.scalars().all()]
    return ConversationListResponse(items=items, total=len(items))


@router.get("/{conversation_id}/messages", response_model=MessageListResponse)
async def list_messages(
    conversation_id: uuid.UUID,
    current_user: CurrentUser,
    db: DbSession,
) -> MessageListResponse:
    """Load ordered messages and citations for an owned conversation."""
    conversation = await _get_owned_conversation(
        db,
        conversation_id,
        current_user.id,
        current_user.workspace_id,
    )
    result = await db.execute(
        select(Message)
        .where(Message.conversation_id == conversation.id)
        .order_by(Message.created_at.asc())
    )
    items = [MessageResponse.model_validate(m) for m in result.scalars().all()]
    return MessageListResponse(items=items, total=len(items))


@router.post(
    "/{conversation_id}/messages",
    response_model=ChatTurnResponse,
    status_code=status.HTTP_201_CREATED,
)
async def post_message(
    conversation_id: uuid.UUID,
    payload: MessageCreateRequest,
    current_user: CurrentUser,
    db: DbSession,
    embedding_factory: EmbeddingFactory,
    vector_store_factory: VectorStoreFactory,
    llm_factory: LLMFactory,
) -> ChatTurnResponse:
    """Save a user question, run workspace-scoped RAG, and persist the grounded answer."""
    settings = get_settings()
    conversation = await _get_owned_conversation(
        db,
        conversation_id,
        current_user.id,
        current_user.workspace_id,
    )

    history_result = await db.execute(
        select(Message)
        .where(Message.conversation_id == conversation.id)
        .order_by(Message.created_at.desc())
        .limit(settings.rag_history_messages)
    )
    recent_messages = list(reversed(history_result.scalars().all()))
    history = [
        HistoryMessage(role=msg.role, content=msg.content) for msg in recent_messages
    ]

    if conversation.title == DEFAULT_CONVERSATION_TITLE:
        conversation.title = _build_auto_title(payload.content)

    # Persist the user message before calling external providers so state is never lost.
    user_message = Message(
        conversation_id=conversation.id,
        role=MessageRole.USER.value,
        content=payload.content,
        cited_sources=None,
    )
    conversation.updated_at = datetime.now(UTC)
    db.add(user_message)
    await db.commit()
    await db.refresh(user_message)
    await db.refresh(conversation)

    try:
        rag_result = await answer_question(
            workspace_id=current_user.workspace_id,
            question=payload.content,
            history=history,
            embedding_provider=embedding_factory(),
            vector_store=vector_store_factory(),
            llm_provider=llm_factory(),
        )
    except ProviderConfigurationError as exc:
        logger.warning(
            "rag_chat outcome=config_error conversation_id=%s code=%s",
            conversation.id,
            exc.code,
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=exc.message,
        ) from None
    except Exception as exc:
        logger.warning(
            "rag_chat outcome=provider_error conversation_id=%s error=%s",
            conversation.id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Unable to generate a response right now. Your message was saved.",
        ) from None

    assistant_message = Message(
        conversation_id=conversation.id,
        role=MessageRole.ASSISTANT.value,
        content=rag_result.answer,
        cited_sources=rag_result.cited_sources or None,
    )
    conversation.updated_at = datetime.now(UTC)
    db.add(assistant_message)
    await db.commit()
    await db.refresh(assistant_message)
    await db.refresh(conversation)

    return ChatTurnResponse(
        conversation=ConversationResponse.model_validate(conversation),
        user_message=MessageResponse.model_validate(user_message),
        assistant_message=MessageResponse.model_validate(assistant_message),
    )


@router.delete(
    "/{conversation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_conversation(
    conversation_id: uuid.UUID,
    current_user: CurrentUser,
    db: DbSession,
) -> Response:
    """Delete an owned conversation thread and all its messages."""
    conversation = await _get_owned_conversation(
        db,
        conversation_id,
        current_user.id,
        current_user.workspace_id,
    )
    await db.delete(conversation)
    await db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
