"""RAG chain using LangChain LCEL for question answering."""

from typing import Any

import structlog
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_openai import ChatOpenAI

from src.config import Settings

logger = structlog.get_logger()

SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions based on the provided context. "
    "Use only the information from the context to answer. "
    "If you cannot find the answer in the context, say so clearly.\n\n"
    "Context:\n{context}"
)


def create_rag_chain(
    retriever: VectorStoreRetriever,
    settings: Settings,
) -> Any:
    """Create a RAG chain with retrieval and answer generation.

    Args:
        retriever: Document retriever.
        settings: Application settings.

    Returns:
        A retrieval chain that can be invoked with a question.
    """
    kwargs: dict[str, str] = {}
    if settings.openai_base_url:
        kwargs["base_url"] = settings.openai_base_url
    llm = ChatOpenAI(
        model=settings.chat_model,
        api_key=settings.openai_api_key,  # type: ignore[arg-type]
        **kwargs,  # type: ignore[arg-type]
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "{input}"),
        ]
    )

    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)

    logger.info("created_rag_chain", model=settings.chat_model)
    return rag_chain


def query_documents(
    question: str,
    settings: Settings,
    k: int | None = None,
) -> dict[str, str | list[str]]:
    """Query documents using the RAG chain.

    Args:
        question: The question to ask.
        settings: Application settings.
        k: Number of documents to retrieve.

    Returns:
        Dictionary with answer and source documents.
    """
    from src.retriever import get_retriever

    retriever = get_retriever(settings, k=k)
    chain = create_rag_chain(retriever, settings)

    result = chain.invoke({"input": question})

    sources = []
    for doc in result.get("context", []):
        source = doc.metadata.get("source", "unknown")
        if source not in sources:
            sources.append(source)

    return {
        "answer": result.get("answer", ""),
        "sources": sources,
    }
