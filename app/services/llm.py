from typing import Any, Literal, Protocol

from langchain_core.messages import BaseMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.services.embeddings import ProviderConfigurationError

AgentIntent = Literal[
    "knowledge",
    "ticket_lookup",
    "create_ticket",
    "mixed",
    "greeting",
    "unsupported",
]


class GroundedAnswer(BaseModel):
    """Structured output contract returned by the RAG LLM step."""

    answer: str = Field(
        description="Concise, helpful answer grounded strictly in the provided sources."
    )
    has_sufficient_evidence: bool = Field(
        description=(
            "True only if the provided sources directly support the answer. "
            "False if the answer is missing, ambiguous, or requires guessing."
        )
    )
    cited_source_ids: list[str] = Field(
        default_factory=list,
        description=(
            "Exact source IDs (e.g. 'S1', 'S2') that directly support the answer. "
            "Must be empty when has_sufficient_evidence is false."
        ),
    )


class IntentClassification(BaseModel):
    """Structured routing and argument extraction output for the agent graph."""

    intent: AgentIntent = Field(
        description=(
            "Route the user request into exactly one intent: "
            "'knowledge' (policy/doc Q&A), "
            "'ticket_lookup' (check status/details of an existing support ticket), "
            "'create_ticket' (open/create a new support ticket without a policy question), "
            "'mixed' (both a policy/doc question and creating a support ticket), "
            "'greeting' (greetings, thanks, farewells, or questions about who you are / what you can do), or "
            "'unsupported' (requests outside documents and support tickets, including live weather, news, emails, refunds, or web access)."
        )
    )
    greeting_reply: str | None = Field(
        default=None,
        description=(
            "Short, friendly reply when intent is 'greeting' (e.g., hello, thanks, who are you, "
            "or explaining what Cognexa can help with). Never answer company policy questions here "
            "or claim access to live external info like weather or the web."
        ),
    )
    ticket_id: str | None = Field(
        default=None,
        description="Support ticket UUID if explicitly provided by the user.",
    )
    list_tickets: bool = Field(
        default=False,
        description=(
            "True when intent is 'ticket_lookup' and the user wants to count, list, "
            "or view multiple tickets (e.g., 'How many open tickets do I have?', 'Show my tickets')."
        ),
    )
    ticket_status_filter: Literal["open", "in_progress", "resolved", "closed"] | None = Field(
        default=None,
        description=(
            "Optional status filter when list_tickets is true (e.g., 'open' for "
            "'how many open tickets?'). Leave null if no status was specified."
        ),
    )
    has_enough_ticket_details: bool = Field(
        default=False,
        description=(
            "True ONLY if the user explicitly described the concrete problem or request "
            "(e.g., cracked screen, VPN login error, battery not charging, software access needed). "
            "False if the request is vague or omits what is actually wrong "
            "(e.g., 'create a ticket for my laptop', 'open a support request', 'I need help')."
        ),
    )
    ticket_title: str | None = Field(
        default=None,
        description=(
            "Concise 3-200 char ticket title based ONLY on details the user stated. "
            "Leave null when has_enough_ticket_details is false."
        ),
    )
    ticket_description: str | None = Field(
        default=None,
        description=(
            "Concrete description of the issue based ONLY on details the user stated. "
            "Leave null when has_enough_ticket_details is false. "
            "NEVER paraphrase the command into filler like 'User wants to create a ticket for their laptop.'"
        ),
    )


class LLMProvider(Protocol):
    model_name: str

    async def generate_grounded_answer(
        self,
        messages: list[BaseMessage],
    ) -> GroundedAnswer: ...

    async def classify_intent(
        self,
        messages: list[BaseMessage],
    ) -> IntentClassification: ...


class OpenAIChatProvider:
    """Chat LLM adapter for OpenRouter or OpenAI via langchain-openai."""

    def __init__(
        self,
        api_key: str,
        model_name: str,
        *,
        base_url: str | None = None,
        default_headers: dict[str, str] | None = None,
        temperature: float = 0.1,
        timeout_seconds: int = 30,
    ) -> None:
        self.model_name = model_name
        kwargs: dict[str, Any] = {
            "model": model_name,
            "api_key": api_key,
            "temperature": temperature,
            "timeout": timeout_seconds,
            "max_retries": 1,
        }
        if base_url:
            kwargs["base_url"] = base_url
        if default_headers:
            kwargs["default_headers"] = default_headers

        chat_model = ChatOpenAI(**kwargs)
        # function_calling works reliably across OpenRouter-routed models.
        self._grounded_structured = chat_model.with_structured_output(
            GroundedAnswer,
            method="function_calling",
        )
        self._intent_structured = chat_model.with_structured_output(
            IntentClassification,
            method="function_calling",
        )

    async def generate_grounded_answer(
        self,
        messages: list[BaseMessage],
    ) -> GroundedAnswer:
        result = await self._grounded_structured.ainvoke(messages)
        if isinstance(result, GroundedAnswer):
            return result
        return GroundedAnswer.model_validate(result)

    async def classify_intent(
        self,
        messages: list[BaseMessage],
    ) -> IntentClassification:
        result = await self._intent_structured.ainvoke(messages)
        if isinstance(result, IntentClassification):
            return result
        return IntentClassification.model_validate(result)


def get_llm_provider() -> LLMProvider:
    """Build the configured chat LLM provider (OpenRouter preferred, OpenAI fallback)."""
    settings = get_settings()

    if settings.openrouter_api_key:
        return OpenAIChatProvider(
            api_key=settings.openrouter_api_key,
            model_name=settings.llm_model,
            base_url=settings.openrouter_base_url,
            default_headers={"X-Title": settings.app_name},
            temperature=settings.llm_temperature,
            timeout_seconds=settings.llm_timeout_seconds,
        )

    if settings.openai_api_key:
        return OpenAIChatProvider(
            api_key=settings.openai_api_key,
            model_name=settings.llm_model,
            base_url=settings.openai_base_url,
            temperature=settings.llm_temperature,
            timeout_seconds=settings.llm_timeout_seconds,
        )

    raise ProviderConfigurationError(
        code="MISSING_LLM_KEY",
        message="Set OPENROUTER_API_KEY (or OPENAI_API_KEY) in .env.",
    )
