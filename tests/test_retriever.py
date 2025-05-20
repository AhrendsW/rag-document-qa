"""Tests for the retriever module."""

from src.config import Settings
from src.retriever import get_vectorstore


def test_get_vectorstore_creates_instance(settings: Settings) -> None:
    """Test that get_vectorstore returns a Chroma instance."""
    vectorstore = get_vectorstore(settings)
    assert vectorstore is not None
