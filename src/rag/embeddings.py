"""Embeddings client backed by a local LM Studio server (OpenAI-compatible API)."""

from langchain_openai import OpenAIEmbeddings

from rag.config import settings


def get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        base_url=settings.lm_studio_base_url,
        api_key=settings.lm_studio_api_key,
        check_embedding_ctx_length=False,
    )
