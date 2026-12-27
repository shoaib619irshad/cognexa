from typing import Any, Protocol

from langchain_openai import OpenAIEmbeddings

from app.core.config import get_settings


class ProviderConfigurationError(Exception):
    """Raised when a required external AI or vector provider is not configured."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class EmbeddingProvider(Protocol):
    model_name: str

    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


class OpenAIEmbeddingProvider:
    """Embedding adapter for OpenRouter or OpenAI via langchain-openai."""

    def __init__(
        self,
        api_key: str,
        model_name: str,
        *,
        base_url: str | None = None,
        default_headers: dict[str, str] | None = None,
        check_embedding_ctx_length: bool = True,
    ) -> None:
        self.model_name = model_name
        kwargs: dict[str, Any] = {
            "model": model_name,
            "api_key": api_key,
            "check_embedding_ctx_length": check_embedding_ctx_length,
        }
        if base_url:
            kwargs["base_url"] = base_url
        if default_headers:
            kwargs["default_headers"] = default_headers
        self._client = OpenAIEmbeddings(**kwargs)

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return await self._client.aembed_documents(texts)

    async def embed_query(self, text: str) -> list[float]:
        return await self._client.aembed_query(text)


def get_embedding_provider() -> EmbeddingProvider:
    """Build the configured embedding provider (OpenRouter preferred, OpenAI fallback)."""
    settings = get_settings()

    if settings.openrouter_api_key:
        return OpenAIEmbeddingProvider(
            api_key=settings.openrouter_api_key,
            model_name=settings.embedding_model,
            base_url=settings.openrouter_base_url,
            default_headers={"X-Title": settings.app_name},
            # OpenRouter expects raw text strings and rejects token-ID arrays
            # produced by tiktoken pre-tokenization (which also fails on "openai/" prefixes).
            check_embedding_ctx_length=False,
        )

    if settings.openai_api_key:
        return OpenAIEmbeddingProvider(
            api_key=settings.openai_api_key,
            model_name=settings.embedding_model,
            base_url=settings.openai_base_url,
        )

    raise ProviderConfigurationError(
        code="MISSING_EMBEDDING_KEY",
        message="Set OPENROUTER_API_KEY (or OPENAI_API_KEY) in .env.",
    )
