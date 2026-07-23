#!/usr/bin/env python
"""Browse what's stored in the Chroma vector store.

Run via: streamlit run app.py, then open this page from the sidebar.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd
import streamlit as st

from rag.config import settings
from rag.vectorstore import list_documents

st.set_page_config(page_title="Vectorstore Browser", page_icon="🗄️")
st.title("Vectorstore Browser")
st.caption(f"Collection: `{settings.collection_name}` — {settings.chroma_persist_dir}")

data = list_documents()
ids = data["ids"]

if not ids:
    st.info("No chunks stored yet. Run scripts/ingest.py to add documents.")
    st.stop()

rows = []
for chunk_id, content, metadata in zip(ids, data["documents"], data["metadatas"]):
    metadata = metadata or {}
    rows.append(
        {
            "id": chunk_id,
            "source": metadata.get("source", "unknown"),
            "categoria": metadata.get("categoria", "-"),
            "preview": content[:200],
        }
    )

df = pd.DataFrame(rows)

st.metric("Total chunks", len(df))

sources = sorted(df["source"].unique())
selected_sources = st.multiselect("Filter by source", sources, default=sources)

categories = sorted(df["categoria"].unique())
selected_categories = st.multiselect("Filter by categoria", categories, default=categories)

filtered = df[df["source"].isin(selected_sources) & df["categoria"].isin(selected_categories)]

st.dataframe(filtered, use_container_width=True, hide_index=True)

selected_id = st.selectbox("View full chunk", filtered["id"])
if selected_id:
    idx = ids.index(selected_id)
    st.json(data["metadatas"][idx] or {})
    st.text(data["documents"][idx])
