"""LLM-based reranking of retrieved documents.

The relevance prompt below is a placeholder meant to be tuned later.
"""

import re

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from rag.config import settings
from rag.llm import get_llm

RERANK_PROMPT = ChatPromptTemplate.from_template(
    """Rate how relevant the document below is for answering the question.
        Respond with a single integer from 0 (not relevant) to 10 (highly relevant).
        Do not explain your answer.

        Question: {question}

        Document:
        {document}

        Relevance score:"""
)


def _score_document(llm, question: str, document: Document) -> int:
    chain = RERANK_PROMPT | llm
    response = chain.invoke({"question": question, "document": document.page_content})
    match = re.search(r"\d+", response.content)
    return int(match.group()) if match else 0


def rerank(
    question: str, documents: list[Document], top_n: int | None = None
) -> list[Document]:
    """Score each document's relevance to the question with the LLM and keep the top N."""
    if not documents:
        return []

    top_n = top_n or settings.rerank_top_n
    llm = get_llm(temperature=0)

    scored = [(_score_document(llm, question, doc), doc) for doc in documents]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [doc for _, doc in scored[:top_n]]
