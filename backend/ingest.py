"""
INGEST.PY — The "learning" phase of RAG
========================================

RAG has two phases:
  1. INGESTION  (this file) — process documents ONCE, store as vectors
  2. RETRIEVAL  (retriever.py) — at query time, find relevant chunks

WHAT IS A VECTOR / EMBEDDING?
------------------------------
A text embedding is a list of ~384 floating point numbers that captures the
*meaning* of a piece of text. Semantically similar sentences end up close
together in this 384-dimensional space.

Example:
  "The dog ran fast"  → [0.12, -0.45, 0.88, ...]
  "The canine sprinted" → [0.11, -0.44, 0.87, ...]  ← almost identical!
  "The stock market crashed" → [0.93, 0.21, -0.33, ...]  ← very different

This is how we do *semantic search* — not keyword matching.

PIPELINE OVERVIEW:
  PDF file → raw text → chunks → embeddings → ChromaDB
"""

import os
import hashlib
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# ------------------------------------------------------------------
# EMBEDDING MODEL
# ------------------------------------------------------------------
# all-MiniLM-L6-v2 is a small (80MB), fast, and high-quality model
# from SBERT (Sentence-BERT). It outputs 384-dim vectors.
# It runs locally on CPU — no API key, no cost.
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Where ChromaDB will persist its data on disk
CHROMA_PERSIST_DIR = "./chroma_db"


def get_embeddings():
    """
    Returns the embedding model. We load it once and reuse it.
    HuggingFaceEmbeddings wraps sentence-transformers in LangChain's interface.
    """
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"device": "cpu"},   # change to "cuda" if you have a GPU
        encode_kwargs={"normalize_embeddings": True}
        # Normalizing embeddings makes cosine similarity == dot product,
        # which is faster to compute and standard practice.
    )


def load_and_split_pdf(file_path: str) -> list:
    """
    STEP 1 & 2: Load PDF → Extract text → Split into chunks

    WHY CHUNKING?
    -------------
    LLMs have a context window limit (e.g. 8192 tokens for llama3).
    You can't stuff an entire 100-page PDF into a prompt.
    Instead, we split the doc into small overlapping chunks so we can
    retrieve only the RELEVANT pieces at query time.

    RecursiveCharacterTextSplitter tries to split on paragraphs first,
    then sentences, then words — preserving semantic coherence.

    chunk_size=500    → each chunk is ~500 characters
    chunk_overlap=100 → consecutive chunks share 100 chars
                        (overlap prevents answers being cut at chunk boundaries)
    """
    loader = PyMuPDFLoader(file_path)
    documents = loader.load()
    # Each `document` here has .page_content (text) and .metadata (page number, etc.)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500 ,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""]
        # It tries each separator in order, picks the first that produces
        # chunks smaller than chunk_size.
    )
    chunks = splitter.split_documents(documents)

    # Attach a source name to each chunk's metadata for citation later
    filename = os.path.basename(file_path)
    for chunk in chunks:
        chunk.metadata["source_file"] = filename

    print(f"[Ingest] {filename}: {len(documents)} pages → {len(chunks)} chunks")
    return chunks


def get_or_create_vectorstore(embeddings) -> Chroma:
    """
    Returns the ChromaDB vector store, creating it if it doesn't exist.

    WHAT IS CHROMADB?
    -----------------
    ChromaDB is a vector database — a DB optimized for storing and
    searching high-dimensional vectors (embeddings).

    Unlike a SQL DB where you query by exact value, you query ChromaDB
    with a vector and it returns the N most similar stored vectors.
    This is called Approximate Nearest Neighbor (ANN) search.

    ChromaDB runs in-process (no server needed) and persists to disk.
    """
    return Chroma(
        persist_directory=CHROMA_PERSIST_DIR,
        embedding_function=embeddings,
        collection_name="rag_documents"
    )


def ingest_pdf(file_path: str) -> dict:
    """
    Full ingestion pipeline for a single PDF.
    Returns a summary dict.
    """
    embeddings = get_embeddings()
    chunks = load_and_split_pdf(file_path)

    if not chunks:
        return {"status": "error", "message": "No text extracted from PDF"}

    vectorstore = get_or_create_vectorstore(embeddings)

    # STEP 3: Embed + Store
    # LangChain calls embeddings.embed_documents(chunk.page_content) for each chunk
    # then stores (text, embedding, metadata) in ChromaDB.
    # This is the computationally expensive step — ~1-3 seconds per PDF page on CPU.
    # Add in batches to avoid ChromaDB's batch size limit
    batch_size = 500
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        vectorstore.add_documents(batch)
        print(f"[Ingest] Stored batch {i//batch_size + 1}/{(len(chunks)-1)//batch_size + 1}")

    print(f"[Ingest] Stored {len(chunks)} chunks in ChromaDB")
    return {
        "status": "success",
        "chunks_stored": len(chunks),
        "filename": os.path.basename(file_path)
    }
