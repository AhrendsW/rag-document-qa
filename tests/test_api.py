"""Tests for the FastAPI application."""

from unittest.mock import patch

from fastapi.testclient import TestClient

from src.api import app

client = TestClient(app)


def test_health_endpoint() -> None:
    """Test the health check endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_health_returns_correct_structure() -> None:
    """Test that health endpoint returns a dict with 'status' key."""
    response = client.get("/health")
    data = response.json()
    assert "status" in data
    assert isinstance(data["status"], str)


def test_ingest_invalid_file_type() -> None:
    """Test ingestion with unsupported file type."""
    response = client.post("/ingest", json={"file_path": "test.docx"})
    assert response.status_code == 400
    assert "Unsupported" in response.json()["detail"]


def test_ingest_missing_file() -> None:
    """Test ingestion with non-existent file."""
    response = client.post("/ingest", json={"file_path": "/nonexistent/file.txt"})
    assert response.status_code == 404


def test_query_requires_question() -> None:
    """Test that query endpoint requires a question field."""
    response = client.post("/query", json={})
    assert response.status_code == 422


@patch("src.api.ingest_file")
def test_successful_ingestion(mock_ingest_file) -> None:  # type: ignore[no-untyped-def]
    """Test successful document ingestion with mocked ingest_file."""
    mock_ingest_file.return_value = {
        "file_path": "/path/to/document.txt",
        "documents_count": 3,
        "chunks_count": 10,
    }

    response = client.post("/ingest", json={"file_path": "/path/to/document.txt"})
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["documents_count"] == 3
    assert data["chunks_count"] == 10
    assert data["file_path"] == "/path/to/document.txt"


@patch("src.api.query_documents")
def test_query_with_mocked_query_documents(mock_query) -> None:  # type: ignore[no-untyped-def]
    """Test query endpoint with mocked query_documents."""
    mock_query.return_value = {
        "answer": "Python is a programming language.",
        "sources": ["doc1.pdf", "doc2.pdf"],
    }

    response = client.post(
        "/query",
        json={"question": "What is Python?", "k": 4},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "Python is a programming language."
    assert "doc1.pdf" in data["sources"]
    assert "doc2.pdf" in data["sources"]


@patch("src.api.query_documents")
def test_query_error_returns_500(mock_query) -> None:  # type: ignore[no-untyped-def]
    """Test that query endpoint returns 500 on unexpected errors."""
    mock_query.side_effect = RuntimeError("Something went wrong")

    response = client.post(
        "/query",
        json={"question": "What is Python?"},
    )
    assert response.status_code == 500
    assert "Something went wrong" in response.json()["detail"]
