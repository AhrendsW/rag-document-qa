"""Tests for the configuration module."""

from src.config import Settings, get_settings


def test_default_settings(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Test that default settings have expected values when env is clean."""
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
    monkeypatch.delenv("CHAT_MODEL", raising=False)
    monkeypatch.delenv("CHROMA_PERSIST_DIR", raising=False)
    monkeypatch.delenv("CHROMA_COLLECTION", raising=False)
    monkeypatch.delenv("CHUNK_SIZE", raising=False)
    monkeypatch.delenv("CHUNK_OVERLAP", raising=False)
    monkeypatch.delenv("RETRIEVER_K", raising=False)
    settings = Settings(_env_file=None, openai_api_key="test-key")  # type: ignore[call-arg]
    assert settings.embedding_model == "text-embedding-3-small"
    assert settings.chat_model == "gpt-4o-mini"
    assert settings.chroma_persist_dir == "./chroma_data"
    assert settings.chroma_collection == "documents"
    assert settings.chunk_size == 1000
    assert settings.chunk_overlap == 200
    assert settings.retriever_k == 4
    assert settings.host == "0.0.0.0"
    assert settings.port == 8000


def test_custom_settings() -> None:
    """Test that custom settings override defaults."""
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        openai_api_key="custom-key",
        embedding_model="text-embedding-ada-002",
        chat_model="gpt-4o",
        chroma_persist_dir="/tmp/chroma",
        chroma_collection="my_docs",
        chunk_size=500,
        chunk_overlap=100,
        retriever_k=8,
    )
    assert settings.openai_api_key == "custom-key"
    assert settings.embedding_model == "text-embedding-ada-002"
    assert settings.chat_model == "gpt-4o"
    assert settings.chroma_persist_dir == "/tmp/chroma"
    assert settings.chroma_collection == "my_docs"
    assert settings.chunk_size == 500
    assert settings.chunk_overlap == 100
    assert settings.retriever_k == 8


def test_get_settings_returns_settings_instance() -> None:
    """Test that get_settings returns a Settings instance."""
    settings = get_settings()
    assert isinstance(settings, Settings)


def test_openai_base_url_default_is_none(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Test that openai_base_url defaults to None when env is clean."""
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    settings = Settings(_env_file=None, openai_api_key="test-key")  # type: ignore[call-arg]
    assert settings.openai_base_url is None


def test_openai_base_url_can_be_set() -> None:
    """Test that openai_base_url can be set to a custom URL."""
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        openai_api_key="test-key",
        openai_base_url="https://custom.api.com/v1",
    )
    assert settings.openai_base_url == "https://custom.api.com/v1"
