# RAG Chat

A full-stack Retrieval-Augmented Generation (RAG) system. Upload PDF documents and ask questions — answers are grounded in your documents with source citations, not hallucinated from training data.

---

## Demo

Upload any PDF → ask questions → get answers with cited sources.

The system will refuse to answer questions not covered by the uploaded documents, which is the key property that separates RAG from vanilla LLM chat.

---

## How It Works

```
PDF Upload
   ↓
Text Extraction (PyMuPDF)
   ↓
Chunking (RecursiveCharacterTextSplitter)
   ↓
Embedding (sentence-transformers/all-MiniLM-L6-v2, runs locally)
   ↓
Vector Storage (ChromaDB, persisted to disk)

User Question
   ↓
Embed Question → Similarity Search (MMR) in ChromaDB
   ↓
Top-k Relevant Chunks Retrieved
   ↓
Chunks + Question → Prompt → Llama 3.1 via Groq API
   ↓
Grounded Answer + Source Citations
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Frontend | React + Vite |
| Backend | Python + FastAPI |
| RAG Framework | LangChain |
| Vector Database | ChromaDB |
| Embeddings | sentence-transformers/all-MiniLM-L6-v2 |
| LLM | Llama 3.1 8B via Groq API |
| PDF Parsing | PyMuPDF |

---

## Project Structure

```
rag-project/
├── backend/
│   ├── main.py          # FastAPI app, API routes
│   ├── ingest.py        # PDF extraction, chunking, embedding, storage
│   ├── retriever.py     # Semantic search over ChromaDB
│   ├── chain.py         # RAG chain, prompt, LLM, conversation history
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   └── components/
│   │       ├── ChatWindow.jsx
│   │       └── PDFUploader.jsx
│   ├── package.json
│   └── vite.config.js
└── README.md
```

---

## Setup

### Prerequisites

- Python 3.10+
- Node.js 18+
- Groq API key (free) — [console.groq.com](https://console.groq.com)

### Backend

```bash
cd backend

python -m venv venv

# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

pip install -r requirements.txt

# Create .env file
echo GROQ_API_KEY=your_key_here > .env

python main.py
# Running at http://localhost:8000
# API docs at http://localhost:8000/docs
```

### Frontend

```bash
cd frontend
npm install
npm run dev
# Running at http://localhost:5173
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Health check |
| POST | `/upload` | Upload and ingest a PDF |
| POST | `/query` | Ask a question with optional conversation history |

### Query request format

```json
{
  "question": "What are the main findings?",
  "history": [
    { "role": "user", "text": "Summarise the document" },
    { "role": "assistant", "text": "The document covers..." }
  ]
}
```

---

## Key Concepts

**Embeddings** — Text converted to 384-dimensional vectors where semantic similarity maps to geometric proximity. Uses `all-MiniLM-L6-v2`, runs locally on CPU.

**Chunking** — Documents split into overlapping segments (500 chars, 100 overlap) so retrieval is precise rather than document-level.

**MMR Retrieval** — Maximum Marginal Relevance balances similarity with diversity, avoiding retrieval of near-duplicate chunks.

**Conversation History** — Last 3 turns of chat injected into the prompt, enabling follow-up questions without losing context.

**Faithfulness** — The prompt explicitly instructs the LLM to answer only from retrieved context. Questions outside the document scope are declined.

---

## Limitations

- Best suited for text-heavy PDFs (research papers, reports, manuals)
- Very short documents (1-2 pages) may produce inconsistent retrieval due to chunking granularity
- No re-ranking stage — retrieval is pure vector similarity + MMR
- Query rewriting for conversation history is not implemented (follow-ups rely on prompt context only)
