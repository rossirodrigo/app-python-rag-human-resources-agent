"""Environment configuration for the RAG pipeline.

All models run locally through LM Studio's OpenAI-compatible server, so
switching models only requires changing env vars -- no code changes needed.
"""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


@dataclass(frozen=True)
class Settings:
    lm_studio_base_url: str = os.getenv("LM_STUDIO_BASE_URL", "http://localhost:1234/v1")
    lm_studio_api_key: str = os.getenv("LM_STUDIO_API_KEY", "lm-studio")

    chat_model: str = os.getenv("CHAT_MODEL", "google/gemma-3n-e4b")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-embeddinggemma-300m")

    chunk_size: int = _env_int("CHUNK_SIZE", 1000)
    chunk_overlap: int = _env_int("CHUNK_OVERLAP", 150)

    retrieval_k: int = _env_int("RETRIEVAL_K", 10)
    rerank_top_n: int = _env_int("RERANK_TOP_N", 4)

    data_raw_dir: str = os.getenv("DATA_RAW_DIR", "data/raw")
    chroma_persist_dir: str = os.getenv("CHROMA_PERSIST_DIR", "data/chroma_db")
    collection_name: str = os.getenv("COLLECTION_NAME", "hr_documents")


settings = Settings()
