"""Shared test fixtures."""

import tempfile
from pathlib import Path

import pytest

from src.config import Settings


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Return test settings with temporary directories."""
    return Settings(
        openai_api_key="test-key-12345",
        chroma_persist_dir=str(tmp_path / "chroma"),
        chroma_collection="test_collection",
        chunk_size=500,
        chunk_overlap=100,
    )


@pytest.fixture
def sample_txt_file() -> str:
    """Create a temporary text file for testing."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write(
            "Python is a programming language.\n"
            "It was created by Guido van Rossum.\n"
            "Python is widely used in data science and AI.\n"
            "The language emphasizes code readability.\n"
        )
        return f.name


@pytest.fixture
def sample_md_file() -> str:
    """Create a temporary markdown file for testing."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".md", delete=False) as f:
        f.write(
            "# Introduction\n\n"
            "This is a markdown document about machine learning.\n\n"
            "## Neural Networks\n\n"
            "Neural networks are computational models inspired by the brain.\n"
        )
        return f.name
