"""CLI interface for RAG Document Q&A."""

import typer
from rich.console import Console
from rich.panel import Panel

from src.chain import query_documents
from src.config import get_settings
from src.ingest import ingest_file

app = typer.Typer(
    name="rag-qa",
    help="RAG pipeline for Q&A over PDF/TXT/MD documents.",
)
console = Console()


@app.command()
def ingest(
    file_path: str = typer.Argument(..., help="Path to the document file to ingest."),
) -> None:
    """Ingest a document into the vector store."""
    settings = get_settings()
    try:
        result = ingest_file(file_path, settings)
        console.print(
            Panel(
                f"[green]Ingested successfully![/green]\n"
                f"File: [cyan]{result['file_path']}[/cyan]\n"
                f"Documents: [yellow]{result['documents_count']}[/yellow]\n"
                f"Chunks: [yellow]{result['chunks_count']}[/yellow]",
                title="Ingestion Result",
            )
        )
    except (ValueError, FileNotFoundError) as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(code=1) from e


@app.command()
def query(
    question: str = typer.Argument(..., help="Question to ask about the documents."),
    k: int = typer.Option(4, "--k", "-k", help="Number of documents to retrieve."),
) -> None:
    """Query documents using RAG."""
    settings = get_settings()
    try:
        result = query_documents(question=question, settings=settings, k=k)
        console.print(Panel(str(result["answer"]), title="Answer"))
        if result["sources"]:
            console.print("\n[bold]Sources:[/bold]")
            for source in result["sources"]:
                console.print(f"  - [dim]{source}[/dim]")
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(code=1) from e


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", "--host", help="Host to bind to."),
    port: int = typer.Option(8000, "--port", "-p", help="Port to bind to."),
) -> None:
    """Start the FastAPI server."""
    import uvicorn

    console.print(f"[green]Starting server at http://{host}:{port}[/green]")
    uvicorn.run("src.api:app", host=host, port=port, reload=True)


def main() -> None:
    """Entry point for the CLI."""
    app()


if __name__ == "__main__":
    main()
