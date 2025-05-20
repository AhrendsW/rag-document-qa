"""Document ingestion pipeline: load, split, and store in vector database."""

from pathlib import Path

import structlog
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import Settings

logger = structlog.get_logger()

LOADER_MAP: dict[str, type] = {
    ".pdf": PyPDFLoader,
    ".txt": TextLoader,
    ".md": TextLoader,
}


def load_document(file_path: str) -> list[Document]:
    """Load a document from file path based on extension.

    Args:
        file_path: Path to the document file.

    Returns:
        List of loaded Document objects.

    Raises:
        ValueError: If the file type is not supported.
    """
    path = Path(file_path)
    ext = path.suffix.lower()

    loader_class = LOADER_MAP.get(ext)
    if loader_class is None:
        raise ValueError(f"Unsupported file type: {ext}. Supported: {list(LOADER_MAP.keys())}")

    logger.info("loading_document", file_path=file_path, file_type=ext)
    loader = loader_class(file_path)
    return list(loader.load())


def split_documents(
    documents: list[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[Document]:
    """Split documents into chunks.

    Args:
        documents: List of documents to split.
        chunk_size: Maximum size of each chunk.
        chunk_overlap: Overlap between chunks.

    Returns:
        List of document chunks.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )
    chunks = splitter.split_documents(documents)
    logger.info("split_documents", original_count=len(documents), chunks_count=len(chunks))
    return chunks


def store_documents(
    chunks: list[Document],
    settings: Settings,
) -> Chroma:
    """Store document chunks in ChromaDB vector store.

    Args:
        chunks: Document chunks to store.
        settings: Application settings.

    Returns:
        Chroma vector store instance.
    """
    kwargs: dict[str, str] = {}
    if settings.openai_base_url:
        kwargs["base_url"] = settings.openai_base_url
    embeddings = OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.openai_api_key,  # type: ignore[arg-type]
        **kwargs,  # type: ignore[arg-type]
    )
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=settings.chroma_persist_dir,
        collection_name=settings.chroma_collection,
    )
    logger.info("stored_documents", chunks_count=len(chunks))
    return vectorstore


def ingest_file(file_path: str, settings: Settings) -> dict[str, int | str]:
    """Full ingestion pipeline: load, split, store.

    Args:
        file_path: Path to the document file.
        settings: Application settings.

    Returns:
        Dictionary with ingestion results.
    """
    documents = load_document(file_path)
    chunks = split_documents(
        documents,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    store_documents(chunks, settings)
    return {
        "file_path": file_path,
        "documents_count": len(documents),
        "chunks_count": len(chunks),
    }
