from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Cognexa"
    app_env: str = "development"
    debug: bool = False
    sql_echo: bool = False
    database_url: str

    # Auth / JWT
    secret_key: str
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 30
    refresh_token_expire_days: int = 7

    # Demo workspace & seed admin
    default_workspace_name: str = "Cognexa Demo"
    seed_admin_email: str = "admin@cognexa.local"
    seed_admin_password: str | None = None

    # LLM & Embeddings (OpenRouter preferred, direct OpenAI supported)
    openrouter_api_key: str | None = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openai_api_key: str | None = None
    openai_base_url: str | None = None
    embedding_model: str = "openai/text-embedding-3-small"
    llm_model: str = "openai/gpt-4o-mini"
    llm_temperature: float = 0.1
    llm_timeout_seconds: int = 30

    # RAG retrieval
    rag_top_k: int = 5
    rag_history_messages: int = 6

    # Speech (local faster-whisper STT + edge-tts neural TTS)
    stt_model: str = "base"
    stt_device: str = "cpu"
    stt_compute_type: str = "int8"
    max_audio_size_mb: int = 10
    max_audio_duration_seconds: int = 120
    tts_voice: str = "en-US-AriaNeural"
    tts_max_chars: int = 2000

    # Pinecone (vector store)
    pinecone_api_key: str | None = None
    pinecone_index_name: str = "cognexa-docs"

    # Document ingestion & chunking
    upload_dir: str = "storage/uploads"
    max_upload_size_mb: int = 10
    chunk_size_tokens: int = 600
    chunk_overlap_tokens: int = 100


@lru_cache
def get_settings() -> Settings:
    return Settings()
