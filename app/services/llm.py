from typing import Any, Protocol

from langchain_core.messages import BaseMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.services.embeddings import ProviderConfigurationError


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


class LLMProvider(Protocol):
    model_name: str

    async def generate_grounded_answer(
        self,
        messages: list[BaseMessage],
    ) -> GroundedAnswer: ...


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
        self._structured = chat_model.with_structured_output(
            GroundedAnswer,
            method="function_calling",
        )

    async def generate_grounded_answer(
        self,
        messages: list[BaseMessage],
    ) -> GroundedAnswer:
        result = await self._structured.ainvoke(messages)
        if isinstance(result, GroundedAnswer):
            return result
        return GroundedAnswer.model_validate(result)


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
