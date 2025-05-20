"""Tests for the CLI interface."""

from typer.testing import CliRunner

from src.cli import app

runner = CliRunner()


def test_ingest_help() -> None:
    """Test that ingest --help shows expected options."""
    result = runner.invoke(app, ["ingest", "--help"])
    assert result.exit_code == 0
    assert "Ingest a document" in result.output
    assert "FILE_PATH" in result.output


def test_query_help() -> None:
    """Test that query --help shows expected options."""
    result = runner.invoke(app, ["query", "--help"])
    assert result.exit_code == 0
    assert "Query documents" in result.output
    assert "QUESTION" in result.output
    assert "--k" in result.output


def test_serve_help() -> None:
    """Test that serve --help shows expected options."""
    result = runner.invoke(app, ["serve", "--help"])
    assert result.exit_code == 0
    assert "Start the FastAPI server" in result.output
    assert "--host" in result.output
    assert "--port" in result.output


def test_ingest_invalid_file_shows_error() -> None:
    """Test that ingesting a file with unsupported extension shows an error."""
    result = runner.invoke(app, ["ingest", "document.docx"])
    assert result.exit_code == 1
    assert "Error" in result.output


def test_app_help() -> None:
    """Test that the main app --help shows all commands."""
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "ingest" in result.output
    assert "query" in result.output
    assert "serve" in result.output
