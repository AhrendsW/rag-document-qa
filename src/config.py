"""Application configuration via pydantic-settings."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    openai_api_key: str = ""
    openai_base_url: str | None = None
    embedding_model: str = "text-embedding-3-small"
    chat_model: str = "gpt-4o-mini"
    chroma_persist_dir: str = "./chroma_data"
    chroma_collection: str = "documents"
    chunk_size: int = 1000
    chunk_overlap: int = 200
    retriever_k: int = 4
    host: str = "0.0.0.0"
    port: int = 8000


def get_settings() -> Settings:
    """Return settings instance."""
    return Settings()
