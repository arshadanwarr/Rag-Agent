"""
FastAPI backend for the RAG Q&A agent.

Exposes:
  POST /chat    -> streams the agent's response (SSE)
  POST /upload  -> upload a document, ingest it into the vector store
  GET  /health  -> basic health check

Run with:
  uvicorn main:app --reload --port 8000
"""

from pathlib import Path

from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from agent import stream_agent_response
from ingest import ingest_file, DOCS_DIR

app = FastAPI(title="RAG Q&A Agent API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str
    thread_id: str = "default-session"


@app.post("/chat")
async def chat(request: ChatRequest):
    async def event_stream():
        async for chunk in stream_agent_response(request.message, request.thread_id):
            safe_chunk = chunk.replace("\n", "\\n")
            yield f"data: {safe_chunk}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    allowed_ext = (".txt", ".md", ".pdf")
    suffix = Path(file.filename).suffix.lower()

    if suffix not in allowed_ext:
        return {"error": f"Unsupported file type '{suffix}'. Allowed: {allowed_ext}"}

    dest_path = DOCS_DIR / file.filename
    contents = await file.read()
    dest_path.write_bytes(contents)

    try:
        chunk_count = ingest_file(dest_path)
    except Exception as e:
        return {"error": f"Ingestion failed: {str(e)}"}

    return {
        "filename": file.filename,
        "chunks_added": chunk_count,
        "status": "ingested",
    }


@app.get("/health")
async def health():
    return {"status": "ok"}