"""Document retriever using ChromaDB vector store."""

import structlog
from langchain_chroma import Chroma
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_openai import OpenAIEmbeddings

from src.config import Settings

logger = structlog.get_logger()


def get_vectorstore(settings: Settings) -> Chroma:
    """Get or create a ChromaDB vector store.

    Args:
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
    return Chroma(
        persist_directory=settings.chroma_persist_dir,
        collection_name=settings.chroma_collection,
        embedding_function=embeddings,
    )


def get_retriever(settings: Settings, k: int | None = None) -> VectorStoreRetriever:
    """Create a retriever from the vector store.

    Args:
        settings: Application settings.
        k: Number of documents to retrieve (overrides settings).

    Returns:
        A VectorStoreRetriever instance.
    """
    vectorstore = get_vectorstore(settings)
    retriever_k = k or settings.retriever_k
    logger.info("creating_retriever", k=retriever_k)
    return vectorstore.as_retriever(
        search_kwargs={"k": retriever_k},
    )
