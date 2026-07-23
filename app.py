#!/usr/bin/env python
"""Streamlit chat interface for the HR RAG assistant.

Run with: streamlit run app.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from rag.chain import answer_question

st.set_page_config(page_title="HR Assistant", page_icon="🗂️")
st.title("HR Assistant")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    role = "user" if isinstance(message, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.markdown(message.content)

question = st.chat_input("Ask a question about HR policies...")

if question:
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = answer_question(question, st.session_state.messages)
        st.markdown(response.answer)
        if response.sources:
            names = sorted({doc.metadata.get("source", "unknown") for doc in response.sources})
            st.caption("Sources: " + ", ".join(names))

    st.session_state.messages.append(HumanMessage(content=question))
    st.session_state.messages.append(AIMessage(content=response.answer))
