# RAG with LangChain + local models (HR Assistant)

Retrieval-augmented generation assistant for HR documents, using LangChain,
local models served via LM Studio (OpenAI-compatible API), and Chroma.

Both the chat model and the embedding model run locally through LM Studio;
nothing calls an external API. Default models are `google/gemma-3n-e4b`
(chat) and `text-embedding-embeddinggemma-300m` (embeddings), but every model
name and connection setting is read from env vars (see `.env.example`), so
models can be swapped without touching code.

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
  ingest.py       # CLI: ingest documents into Chroma
  chat.py         # CLI: chat loop
app.py            # Streamlit chat interface
data/
  raw/            # source documents (gitignored, except .gitkeep)
  chroma_db/      # persisted vector store (gitignored)
```

## Setup

1. Start LM Studio, load a chat model and an embedding model, and start its
   local server (default `http://localhost:1234`).
2. Install dependencies:

   ```bash
   source .venv/bin/activate
   pip install -r requirements.txt
   cp .env.example .env
   ```

3. Edit `.env` to point at whichever models/ports you loaded in LM Studio.

## Usage

Ingest documents:

```bash
python scripts/ingest.py data/raw/mydoc.pdf
python scripts/ingest.py --dir data/raw
```

Chat with the ingested documents:

```bash
python scripts/chat.py       # CLI
streamlit run app.py         # Streamlit UI
```
