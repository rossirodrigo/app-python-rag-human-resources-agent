"""File loading (pdf/txt/md/docx) and text splitting."""

from pathlib import Path

from langchain_community.document_loaders import (
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.config import settings

_LOADERS = {
    ".pdf": PyPDFLoader,
    ".txt": TextLoader,
    ".md": TextLoader,
    ".docx": Docx2txtLoader,
}


def load_file(path: Path) -> list[Document]:
    loader_cls = _LOADERS.get(path.suffix.lower())
    if loader_cls is None:
        raise ValueError(f"Unsupported file type: {path.suffix} ({path})")
    return loader_cls(str(path)).load()


def load_path(path: str) -> list[Document]:
    """Load a single file or every supported file in a directory."""
    p = Path(path)
    if p.is_dir():
        documents: list[Document] = []
        for file_path in sorted(p.iterdir()):
            if file_path.is_file() and file_path.suffix.lower() in _LOADERS:
                documents.extend(load_file(file_path))
        return documents
    return load_file(p)


def split_documents(documents: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    return splitter.split_documents(documents)
