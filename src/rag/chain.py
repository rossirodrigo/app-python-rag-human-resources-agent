"""History-aware RAG chain: condense -> retrieve -> LLM rerank -> answer."""

from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate

from rag.config import settings
from rag.llm import get_llm
from rag.reranker import rerank
from rag.vectorstore import get_vectorstore

CONDENSE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Given the chat history and a follow-up question, rewrite the follow-up "
            "question as a standalone question in its original language. If there is "
            "no chat history or the question is already standalone, return it unchanged.",
        ),
        ("placeholder", "{chat_history}"),
        ("human", "{question}"),
    ]
)

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful human resources assistant. Answer the question using "
            "only the context below. If the answer isn't in the context, say you "
            "don't know.\n\nContext:\n{context}",
        ),
        ("placeholder", "{chat_history}"),
        ("human", "{question}"),
    ]
)


@dataclass
class RagResponse:
    answer: str
    sources: list[Document]


def _condense_question(llm, question: str, chat_history: list[BaseMessage]) -> str:
    if not chat_history:
        return question
    chain = CONDENSE_PROMPT | llm
    result = chain.invoke({"question": question, "chat_history": chat_history})
    return result.content.strip()


def answer_question(question: str, chat_history: list[BaseMessage] | None = None) -> RagResponse:
    chat_history = chat_history or []
    llm = get_llm()

    standalone_question = _condense_question(llm, question, chat_history)

    retriever = get_vectorstore().as_retriever(search_kwargs={"k": settings.retrieval_k})
    candidates = retriever.invoke(standalone_question)
    top_docs = rerank(standalone_question, candidates)

    context = "\n\n".join(doc.page_content for doc in top_docs)
    chain = ANSWER_PROMPT | llm
    response = chain.invoke(
        {"question": question, "chat_history": chat_history, "context": context}
    )

    return RagResponse(answer=response.content, sources=top_docs)
