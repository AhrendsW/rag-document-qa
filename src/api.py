"""FastAPI application for RAG Document Q&A."""

import structlog
from fastapi import FastAPI, HTTPException

from src.chain import query_documents
from src.config import get_settings
from src.ingest import ingest_file
from src.models import IngestRequest, IngestResponse, QueryRequest, QueryResponse

logger = structlog.get_logger()

app = FastAPI(
    title="RAG Document Q&A",
    description="RAG pipeline for Q&A over PDF/TXT/MD documents",
    version="0.1.0",
)


@app.post("/ingest", response_model=IngestResponse)
def ingest_endpoint(request: IngestRequest) -> IngestResponse:
    """Ingest a document into the vector store."""
    settings = get_settings()
    try:
        result = ingest_file(request.file_path, settings)
        return IngestResponse(
            status="success",
            documents_count=int(result["documents_count"]),
            chunks_count=int(result["chunks_count"]),
            file_path=str(result["file_path"]),
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except (FileNotFoundError, RuntimeError) as e:
        raise HTTPException(status_code=404, detail=str(e)) from e


@app.post("/query", response_model=QueryResponse)
def query_endpoint(request: QueryRequest) -> QueryResponse:
    """Query documents using RAG."""
    settings = get_settings()
    try:
        result = query_documents(
            question=request.question,
            settings=settings,
            k=request.k,
        )
        return QueryResponse(
            answer=str(result["answer"]),
            sources=list(result["sources"]),  # type: ignore[arg-type]
        )
    except Exception as e:
        logger.error("query_failed", error=str(e))
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/health")
def health() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "healthy"}
