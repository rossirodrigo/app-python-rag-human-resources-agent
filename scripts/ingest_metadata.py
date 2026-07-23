"""Use-case-specific metadata rules applied at ingestion time.

Kept separate from src/rag so the core RAG pipeline stays generic; add
rules here as your document set grows (e.g. tagging by folder, filename
pattern, or document type).
"""

from pathlib import Path

from langchain_core.documents import Document


def add_metadata_to_chunks(chunks: list[Document]) -> list[Document]:
    """Attach extra metadata to each chunk based on the ingested path."""
    for chunk in chunks:
        text = chunk.page_content.lower()

        if "férias" in text:
            chunk.metadata["categoria"] = "ferias"
        elif "home office" in text or "remoto" in text:
            chunk.metadata["categoria"] = "home_office"
        elif "conduta" in text or "ética" in text:
            chunk.metadata["categoria"] = "conduta"
        else:
            chunk.metadata["categoria"] = "geral"

    return chunks
