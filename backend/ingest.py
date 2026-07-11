"""
Ingestion pipeline: turns raw documents (.txt, .md, .pdf) into searchable
chunks stored in a local Chroma vector database.

This is the "R" (Retrieval) setup step in RAG. It only needs to run once
per document — after that, the agent just queries the vector store.
"""

from pathlib import Path

from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

DOCS_DIR = (Path(__file__).parent / "documents").resolve()
CHROMA_DIR = (Path(__file__).parent / "chroma_db").resolve()
DOCS_DIR.mkdir(exist_ok=True)

# Embeddings model — must be pulled locally first:
#   ollama pull mxbai-embed-large:335m
EMBEDDING_MODEL = "mxbai-embed-large:335m"

embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)


def _load_single_file(path: Path):
    """Pick the right loader based on file extension."""
    if path.suffix.lower() == ".pdf":
        loader = PyPDFLoader(str(path))
    elif path.suffix.lower() in (".txt", ".md"):
        loader = TextLoader(str(path), encoding="utf-8")
    else:
        raise ValueError(f"Unsupported file type: {path.suffix}")
    return loader.load()


def ingest_file(path: str | Path) -> int:
    """
    Load one file, split it into chunks, embed the chunks, and add them to
    the persistent Chroma vector store. Returns the number of chunks added.
    """
    path = Path(path)
    raw_docs = _load_single_file(path)

    # Chunking strategy: ~800 chars per chunk with 150 char overlap.
    # Overlap prevents important context from being cut in half at chunk
    # boundaries. These numbers are a reasonable default, not universal —
    # tune them per document type (code needs different chunking than prose).
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
    )
    chunks = splitter.split_documents(raw_docs)

    # Tag every chunk with its source filename so the agent can cite it later
    for chunk in chunks:
        chunk.metadata["source"] = path.name

    vector_store = Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings,
    )
    vector_store.add_documents(chunks)

    return len(chunks)


def get_vector_store() -> Chroma:
    """Load the existing persisted vector store (used by the agent's tool)."""
    return Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings,
    )


def ingest_all_in_documents_folder() -> dict:
    """Ingest every supported file currently in DOCS_DIR. Useful for a
    one-off bulk load."""
    results = {}
    for file in DOCS_DIR.iterdir():
        if file.suffix.lower() in (".txt", ".md", ".pdf"):
            results[file.name] = ingest_file(file)
    return results


if __name__ == "__main__":
    # Run this file directly to bulk-ingest everything already sitting in
    # backend/documents/
    results = ingest_all_in_documents_folder()
    if not results:
        print(f"No supported files found in {DOCS_DIR}")
    for filename, count in results.items():
        print(f"Ingested {filename}: {count} chunks")