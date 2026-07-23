"""Chat model client backed by a local LM Studio server (OpenAI-compatible API)."""

from langchain_openai import ChatOpenAI

from rag.config import settings


def get_llm(temperature: float = 0.2) -> ChatOpenAI:
    return ChatOpenAI(
        model=settings.chat_model,
        base_url=settings.lm_studio_base_url,
        api_key=settings.lm_studio_api_key,
        temperature=temperature,
    )
