"""Pydantic models for API request/response schemas."""

from pydantic import BaseModel, Field


class IngestRequest(BaseModel):
    """Request model for document ingestion."""

    file_path: str = Field(..., description="Path to the document file to ingest.")


class IngestResponse(BaseModel):
    """Response model for document ingestion."""

    status: str
    documents_count: int
    chunks_count: int
    file_path: str


class QueryRequest(BaseModel):
    """Request model for querying documents."""

    question: str = Field(..., description="The question to ask about the documents.")
    k: int = Field(default=4, description="Number of documents to retrieve.")


class QueryResponse(BaseModel):
    """Response model for document queries."""

    answer: str
    sources: list[str]


class SourceDocument(BaseModel):
    """Represents a source document used in the answer."""

    content: str
    metadata: dict[str, str]
