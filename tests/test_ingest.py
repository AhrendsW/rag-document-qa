"""Tests for document ingestion."""

import pytest
from langchain_core.documents import Document

from src.ingest import load_document, split_documents


def test_load_txt_document(sample_txt_file: str) -> None:
    """Test loading a text file."""
    docs = load_document(sample_txt_file)
    assert len(docs) > 0
    assert isinstance(docs[0], Document)
    assert "Python" in docs[0].page_content


def test_load_md_document(sample_md_file: str) -> None:
    """Test loading a markdown file."""
    docs = load_document(sample_md_file)
    assert len(docs) > 0
    assert "machine learning" in docs[0].page_content


def test_load_unsupported_format() -> None:
    """Test that unsupported file types raise ValueError."""
    with pytest.raises(ValueError, match="Unsupported file type"):
        load_document("test.docx")


def test_split_documents_basic() -> None:
    """Test document splitting."""
    docs = [Document(page_content="A " * 500, metadata={"source": "test"})]
    chunks = split_documents(docs, chunk_size=200, chunk_overlap=50)
    assert len(chunks) > 1


def test_split_documents_small_doc() -> None:
    """Test that small documents remain as single chunk."""
    docs = [Document(page_content="Small text.", metadata={"source": "test"})]
    chunks = split_documents(docs, chunk_size=1000, chunk_overlap=200)
    assert len(chunks) == 1


def test_split_documents_preserves_metadata() -> None:
    """Test that metadata is preserved after splitting."""
    docs = [Document(page_content="A " * 500, metadata={"source": "test.txt", "page": "1"})]
    chunks = split_documents(docs, chunk_size=200, chunk_overlap=50)
    for chunk in chunks:
        assert chunk.metadata["source"] == "test.txt"
