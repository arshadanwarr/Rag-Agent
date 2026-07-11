# RAG Q&A Agent

A document question-answering agent built with **LangGraph** and **Retrieval-Augmented Generation (RAG)**. Upload your own documents (PDF, TXT, MD), and ask questions grounded in their content — with source citations. Runs entirely on local Ollama models.

## Features

- 📄 **Multi-format ingestion** — supports `.pdf`, `.txt`, and `.md` files
- 🧩 **Smart chunking** — documents are split with overlap to preserve context across chunk boundaries
- 🔍 **Semantic search** — uses local embeddings (`nomic-embed-text`) and a persistent Chroma vector store to find relevant content by meaning, not just keyword matching
- 🤖 **Agentic RAG** — the agent decides when to search the knowledge base via a tool call, rather than blindly retrieving on every message
- 📌 **Source citations** — answers reference which document (and page, for PDFs) the information came from
- ⚡ **Streaming responses** — real-time token streaming to the frontend via Server-Sent Events
- 💬 **Persistent memory** — conversation history is remembered within a session

## Project Structure

```
rag-qa-agent/
├── backend/
│   ├── ingest.py            # Document loading, chunking, embedding pipeline
│   ├── agent.py              # LangGraph agent with search_documents tool
│   ├── main.py                # FastAPI app: /chat and /upload endpoints
│   ├── requirements.txt
│   ├── .env.example
│   ├── documents/             # uploaded source files (gitignored except .gitkeep)
│   └── chroma_db/              # persisted vector store (gitignored, auto-created)
└── frontend/
    ├── index.html              # chat UI + document upload sidebar
    ├── style.css
    └── script.js                # handles uploads and SSE chat streaming
```

## Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com) installed and running locally
- Two Ollama models pulled:
  - A chat model (e.g. `gpt-oss:20b-cloud`, or swap for any model you have)
  - An embeddings model: `ollama pull nomic-embed-text`
- An Ollama API key if using a `:cloud`-tagged chat model — get one at [ollama.com/settings/keys](https://ollama.com/settings/keys)

## Setup

### 1. Backend

```bash
git clone <your-repo-url>
cd rag-qa-agent/backend
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
ollama pull nomic-embed-text
cp .env.example .env
```

Fill in `.env`:
```
OLLAMA_API_KEY=your_key_here
```

Run the server:
```bash
uvicorn main:app --reload --port 8000
```

### 2. Frontend

```bash
cd rag-qa-agent/frontend
python -m http.server 5500
```

Open `http://localhost:5500`.

## Usage

1. Upload a document (PDF, TXT, or MD) using the sidebar — you'll see a confirmation with the number of chunks added to the knowledge base.
2. Ask a question about its content in the chat.
3. Watch the agent call `search_documents`, retrieve relevant chunks, and answer with citations to the source file (and page number, for PDFs).
4. Ask something unrelated to your documents — it should tell you it doesn't know, rather than making something up.

## How It Works

**Ingestion (`ingest.py`):**
Documents are loaded (via `PyPDFLoader` or `TextLoader`), split into ~800-character chunks with 150-character overlap using `RecursiveCharacterTextSplitter`, embedded with `nomic-embed-text`, and stored in a persistent local Chroma database.

**Retrieval (`agent.py`):**
The agent is a LangGraph `StateGraph` with an `agent` node (calls the LLM) and a `tools` node. When the LLM decides a question needs document context, it calls the `search_documents` tool, which performs a similarity search against the vector store and returns the top matching chunks with their source metadata.

**Serving (`main.py`):**
FastAPI exposes `/upload` (ingest a new document on demand) and `/chat` (stream the agent's response via SSE), so the frontend never has to touch the vector store directly.

## Tuning Notes

- **Chunk size/overlap** (`ingest.py`): 800/150 is a reasonable default for prose. Denser technical content may benefit from smaller chunks; long narrative text may do fine with larger ones.
- **Retrieval `k`** (`agent.py`, `search_documents`): currently retrieves the top 4 chunks. Increase for broader context, decrease to reduce noise and token cost.

## Safety Notes

This app accepts file uploads and writes them to disk (`backend/documents/`) without deep validation beyond extension checking. It is intended for local, single-user use — not a hardened multi-tenant deployment.

## Roadmap / Ideas

- [ ] Show retrieved chunks in the UI (not just the final cited answer)
- [ ] Support re-ingesting/updating a document without duplicating chunks
- [ ] Add a "delete document" feature that removes its chunks from the vector store
- [ ] Hybrid search (keyword + semantic) for better recall on exact terms/names
- [ ] Swap Chroma for a hosted vector DB for multi-user/production use

## License

MIT