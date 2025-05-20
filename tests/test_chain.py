"""Tests for the RAG chain module."""

from unittest.mock import MagicMock, patch

from langchain_core.documents import Document

from src.chain import SYSTEM_PROMPT, create_rag_chain, query_documents
from src.config import Settings


def test_system_prompt_contains_context_placeholder() -> None:
    """Test that the system prompt has a context placeholder."""
    assert "{context}" in SYSTEM_PROMPT


def test_system_prompt_provides_instructions() -> None:
    """Test that the system prompt instructs the model properly."""
    assert "context" in SYSTEM_PROMPT.lower()
    assert "answer" in SYSTEM_PROMPT.lower()


@patch("src.chain.create_retrieval_chain")
@patch("src.chain.create_stuff_documents_chain")
@patch("src.chain.ChatOpenAI")
def test_create_rag_chain_returns_chain(
    mock_chat: MagicMock,
    mock_stuff_chain: MagicMock,
    mock_retrieval_chain: MagicMock,
) -> None:
    """Test that create_rag_chain returns a chain object."""
    mock_retriever = MagicMock()
    settings = Settings(openai_api_key="test-key-12345")

    mock_retrieval_chain.return_value = MagicMock()
    result = create_rag_chain(mock_retriever, settings)

    mock_chat.assert_called_once()
    mock_stuff_chain.assert_called_once()
    mock_retrieval_chain.assert_called_once()
    assert result is not None


@patch("src.chain.create_retrieval_chain")
@patch("src.chain.create_stuff_documents_chain")
@patch("src.chain.ChatOpenAI")
def test_create_rag_chain_with_base_url(
    mock_chat: MagicMock,
    mock_stuff_chain: MagicMock,
    mock_retrieval_chain: MagicMock,
) -> None:
    """Test that create_rag_chain passes base_url when configured."""
    mock_retriever = MagicMock()
    settings = Settings(
        openai_api_key="test-key-12345",
        openai_base_url="https://custom.api.com/v1",
    )

    create_rag_chain(mock_retriever, settings)

    call_kwargs = mock_chat.call_args
    assert call_kwargs.kwargs["base_url"] == "https://custom.api.com/v1"


@patch("src.retriever.get_vectorstore")
@patch("src.chain.create_retrieval_chain")
@patch("src.chain.create_stuff_documents_chain")
@patch("src.chain.ChatOpenAI")
def test_query_documents_with_mocked_chain(
    mock_chat: MagicMock,
    mock_stuff_chain: MagicMock,
    mock_retrieval_chain: MagicMock,
    mock_get_vectorstore: MagicMock,
) -> None:
    """Test query_documents returns answer and sources from mocked chain."""
    mock_chain = MagicMock()
    mock_chain.invoke.return_value = {
        "answer": "Python is a programming language.",
        "context": [
            Document(page_content="Python info", metadata={"source": "doc1.pdf"}),
            Document(page_content="More Python", metadata={"source": "doc2.pdf"}),
        ],
    }
    mock_retrieval_chain.return_value = mock_chain

    settings = Settings(openai_api_key="test-key-12345")
    result = query_documents(question="What is Python?", settings=settings)

    assert result["answer"] == "Python is a programming language."
    assert "doc1.pdf" in result["sources"]
    assert "doc2.pdf" in result["sources"]


@patch("src.retriever.get_vectorstore")
@patch("src.chain.create_retrieval_chain")
@patch("src.chain.create_stuff_documents_chain")
@patch("src.chain.ChatOpenAI")
def test_query_documents_extracts_unique_sources(
    mock_chat: MagicMock,
    mock_stuff_chain: MagicMock,
    mock_retrieval_chain: MagicMock,
    mock_get_vectorstore: MagicMock,
) -> None:
    """Test that query_documents deduplicates sources."""
    mock_chain = MagicMock()
    mock_chain.invoke.return_value = {
        "answer": "Answer text.",
        "context": [
            Document(page_content="Chunk 1", metadata={"source": "same_doc.pdf"}),
            Document(page_content="Chunk 2", metadata={"source": "same_doc.pdf"}),
            Document(page_content="Chunk 3", metadata={"source": "other.pdf"}),
        ],
    }
    mock_retrieval_chain.return_value = mock_chain

    settings = Settings(openai_api_key="test-key-12345")
    result = query_documents(question="Test?", settings=settings)

    assert len(result["sources"]) == 2
    assert "same_doc.pdf" in result["sources"]
    assert "other.pdf" in result["sources"]


@patch("src.retriever.get_vectorstore")
@patch("src.chain.create_retrieval_chain")
@patch("src.chain.create_stuff_documents_chain")
@patch("src.chain.ChatOpenAI")
def test_query_documents_handles_empty_context(
    mock_chat: MagicMock,
    mock_stuff_chain: MagicMock,
    mock_retrieval_chain: MagicMock,
    mock_get_vectorstore: MagicMock,
) -> None:
    """Test that query_documents handles missing context gracefully."""
    mock_chain = MagicMock()
    mock_chain.invoke.return_value = {
        "answer": "I don't know.",
    }
    mock_retrieval_chain.return_value = mock_chain

    settings = Settings(openai_api_key="test-key-12345")
    result = query_documents(question="Unknown?", settings=settings)

    assert result["answer"] == "I don't know."
    assert result["sources"] == []
