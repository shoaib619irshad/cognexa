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


@lru_cache
def get_settings() -> Settings:
    return Settings()
