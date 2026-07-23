# HR RAG Assistant

Retrieval-augmented generation assistant for HR documents (policies, code of
conduct, etc.), built with LangChain, Chroma, and local models served through
LM Studio. Includes an LLM-based reranking step and a Streamlit chat UI.

## Structure

```
src/rag/
  config.py       # env vars, model names, chunking/retrieval settings
  loaders.py      # file loading (pdf/txt/md/docx) + text splitting
  embeddings.py   # embeddings client (LM Studio, OpenAI-compatible)
  llm.py          # chat model client (LM Studio, OpenAI-compatible)
  vectorstore.py  # Chroma persistence + document upsert
  reranker.py     # LLM-based reranking of retrieved documents
  chain.py        # history-aware RAG chain (condense -> retrieve -> rerank -> answer)
scripts/
  ingest.py       # CLI to ingest documents into Chroma
  chat.py         # CLI chat loop
app.py            # Streamlit chat interface
data/
  raw/            # source documents (gitignored, except .gitkeep)
  chroma_db/      # persisted vector store (gitignored)
```

## Setup

1. Start [LM Studio](https://lmstudio.ai/), load a chat model and an
   embedding model, and start the local server (default `http://localhost:1234`).
   The default config expects `google/gemma-3n-e4b` for chat and
   `text-embedding-embeddinggemma-300m` for embeddings, but any model loaded
   in LM Studio works if you update the env vars below.
2. Install dependencies:

   ```bash
   source .venv/bin/activate
   pip install -r requirements.txt
   cp .env.example .env
   ```

3. Adjust `.env` if you're using different models, ports, or chunking/retrieval
   settings.

## Usage

Ingest documents:

```bash
python scripts/ingest.py data/raw/mydoc.pdf
python scripts/ingest.py --dir data/raw
```

Chat with the ingested documents (CLI):

```bash
python scripts/chat.py
```

Chat with the ingested documents (Streamlit UI):

```bash
streamlit run app.py
```

## How it works

1. **Ingest**: documents are loaded (pdf/txt/md/docx), split into chunks, embedded,
   and upserted into a persisted Chroma collection.
2. **Chat**: the user's question is condensed against chat history into a
   standalone question, `RETRIEVAL_K` candidate chunks are pulled from Chroma,
   an LLM call scores each candidate's relevance to keep the top `RERANK_TOP_N`,
   and the chat model answers using only that context.

The reranking prompt in `src/rag/reranker.py` is a placeholder and expected to
be tuned further.
