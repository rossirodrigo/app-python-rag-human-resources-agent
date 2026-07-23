"""Chroma persistence and document upsert."""

from langchain_chroma import Chroma
from langchain_core.documents import Document

from rag.config import settings
from rag.embeddings import get_embeddings


def get_vectorstore() -> Chroma:
    return Chroma(
        collection_name=settings.collection_name,
        embedding_function=get_embeddings(),
        persist_directory=settings.chroma_persist_dir,
    )


def upsert_documents(documents: list[Document]) -> int:
    vectorstore = get_vectorstore()
    ids = vectorstore.add_documents(documents)
    return len(ids)


def list_documents() -> dict:
    """Return every stored chunk as a dict with 'ids', 'documents', 'metadatas'."""
    vectorstore = get_vectorstore()
    return vectorstore.get(include=["documents", "metadatas"])
