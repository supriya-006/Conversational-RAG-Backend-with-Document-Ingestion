from functools import lru_cache

from pydantic import AliasChoices, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings, loaded from environment variables / `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Any OpenAI-compatible provider works (OpenAI, Gemini, ...); point
    # `llm_base_url` at the provider's compatibility endpoint.
    llm_api_key: SecretStr = Field(
        validation_alias=AliasChoices("LLM_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY")
    )
    llm_base_url: str | None = None
    llm_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 1536

    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "documents"

    redis_url: str = "redis://localhost:6379/0"
    database_url: str = "sqlite+aiosqlite:///./rag_system.db"

    chunk_size: int = Field(default=500, gt=0)
    chunk_overlap: int = Field(default=100, ge=0)
    max_upload_bytes: int = 10 * 1024 * 1024

    retrieval_top_k: int = Field(default=5, gt=0)
    retrieval_min_score: float = 0.25

    memory_max_messages: int = Field(default=20, gt=0)
    memory_ttl_seconds: int = 60 * 60 * 24
    booking_draft_ttl_seconds: int = 60 * 60

    @field_validator("database_url")
    @classmethod
    def _use_async_sqlite_driver(cls, value: str) -> str:
        # The service talks to the database asynchronously, so a plain
        # `sqlite://` URL is upgraded to the aiosqlite driver.
        if value.startswith("sqlite:///"):
            return value.replace("sqlite:///", "sqlite+aiosqlite:///", 1)
        return value


@lru_cache
def get_settings() -> Settings:
    return Settings()
