# RAG Chat — Learn by Building

A full-stack Retrieval-Augmented Generation system. Upload PDFs, ask questions, get
answers grounded in your documents with source citations.

---

## What You're Building and Why

### The Problem with Plain LLMs

If you ask `llama3` "What does section 4.2 of my thesis say?", it has no idea —
it was never trained on your document. And if you ask it something it partially knows,
it may **hallucinate** — generate plausible-sounding but incorrect text.

### The RAG Solution

RAG (Lewis et al., 2020 — Facebook AI) solves both problems:
1. **Retrieval** — find the relevant passages from your documents
2. **Augmented Generation** — give those passages to the LLM as context

The LLM is now constrained to reason over *real content*, not its training weights.

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     INGESTION PIPELINE                      │
│  (runs once per document, offline)                          │
│                                                             │
│  PDF ──► Text Extraction ──► Chunking ──► Embedding Model  │
│          (PyMuPDF)          (LangChain)   (MiniLM, local)  │
│                                                    │        │
│                                                    ▼        │
│                                              ChromaDB       │
│                                          (vector store)     │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│                      QUERY PIPELINE                         │
│  (runs on every user question)                              │
│                                                             │
│  Question ──► Embed ──► Similarity Search in ChromaDB      │
│                              │                              │
│                              ▼                              │
│                       Top-k Chunks                          │
│                              │                              │
│                              ▼                              │
│              Prompt = "Context: [chunks]\nQ: [question]"   │
│                              │                              │
│                              ▼                              │
│                    Groq API (llama3-8b)                     │
│                              │                              │
│                              ▼                              │
│                  Grounded Answer + Sources                  │
└─────────────────────────────────────────────────────────────┘
```

---

## Core Concepts Explained

### 1. Embeddings

An **embedding** converts text into a fixed-size vector of floats. The magic:
semantically similar texts produce geometrically close vectors.

```
"The cat sat on the mat"    → [0.12, -0.45, 0.88, 0.03, ...]  (384 numbers)
"A feline rested on the rug" → [0.11, -0.44, 0.87, 0.04, ...]  ← very close!
"The stock market crashed"   → [0.93, 0.21, -0.33, 0.67, ...]  ← very different
```

We use **sentence-transformers/all-MiniLM-L6-v2**:
- 80 MB model, runs on CPU
- Trained on 1B+ sentence pairs
- Output: 384-dimensional unit vectors
- Free, no API key, open-source (Apache 2.0)

### 2. Chunking Strategy

You can't embed an entire 100-page PDF as one vector — you'd lose precision.
Instead, split into overlapping chunks:

```
Original: "...The transformer architecture introduced attention. Attention allows
           each token to attend to all others. This enables parallel training..."

Chunk 1: "...The transformer architecture introduced attention. Attention allows
           each token to attend to all others."
Chunk 2: "Attention allows each token to attend to all others. This enables
           parallel training..."   ← 100-char overlap preserves context
```

**Parameters:**
- `chunk_size=500` chars — small enough for precise retrieval
- `chunk_overlap=100` chars — prevents answers being split at boundaries
- `RecursiveCharacterTextSplitter` — respects paragraph/sentence breaks

### 3. Vector Databases

ChromaDB stores `(id, embedding, text, metadata)` tuples and supports:

**Similarity Search** — given a query vector, find the k nearest stored vectors

The math: **Cosine Similarity**
```
similarity(A, B) = (A · B) / (|A| × |B|)

1.0 = identical direction (same meaning)
0.0 = perpendicular (unrelated)
-1.0 = opposite direction (antonyms)
```

Since we normalize our embeddings, this reduces to a simple dot product — fast!

### 4. Maximum Marginal Relevance (MMR)

Plain similarity search can return 4 near-identical chunks (all from the same
paragraph). MMR trades some similarity for diversity:

```
Score(chunk) = λ × similarity(query, chunk) - (1-λ) × max_similarity(chunk, already_selected)
```

`lambda_mult=0.7` means 70% similarity weight, 30% diversity weight.
This gives you better coverage of the document.

### 5. The RAG Prompt

The prompt template is the **most important engineering decision** in RAG:

```
CONTEXT:
[Source 1: thesis.pdf, Page 12]
Transformers use multi-head attention to process sequences in parallel...

[Source 2: thesis.pdf, Page 15]
The attention formula is: Attention(Q,K,V) = softmax(QK^T/√d_k)V...

QUESTION: What is the attention formula?

INSTRUCTIONS: Answer using ONLY the context. If not in context, say so.
```

The instruction "only use context" is called **faithfulness grounding** and is
what separates RAG from hallucination-prone vanilla LLM calls.

### 6. LCEL (LangChain Expression Language)

LangChain's pipe operator composes components:

```python
chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt       # ChatPromptTemplate
    | llm          # ChatGroq
    | StrOutputParser()
)

answer = chain.invoke("What is attention?")
```

Each component's output type matches the next's input type.
This is the **Runnable Protocol** — everything implements `.invoke()`, `.stream()`,
`.batch()`.

---

## Project Structure

```
rag-project/
├── backend/
│   ├── main.py          # FastAPI app — HTTP endpoints
│   ├── ingest.py        # PDF → chunks → embeddings → ChromaDB
│   ├── retriever.py     # semantic search over ChromaDB
│   ├── chain.py         # LLM + retrieval = RAG chain
│   ├── requirements.txt
│   └── .env.example
│
├── frontend/
│   ├── src/
│   │   ├── App.jsx               # root component + state
│   │   └── components/
│   │       ├── PDFUploader.jsx   # drag-drop upload UI
│   │       └── ChatWindow.jsx    # chat + sources display
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
│
└── README.md
```

---

## Setup Instructions

### Prerequisites
- Python 3.10+
- Node.js 18+
- A free Groq API key → https://console.groq.com

---

### Backend Setup

```bash
cd backend

# Create virtual environment (keeps dependencies isolated)
python -m venv venv

# Activate it
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install dependencies (~500MB, mostly sentence-transformers + torch)
pip install -r requirements.txt

# Set up environment
cp .env.example .env
# Edit .env and paste your Groq API key

# Run the server
python main.py
# Server starts at http://localhost:8000
# Visit http://localhost:8000/docs for interactive API explorer (Swagger UI)
```

### Frontend Setup

```bash
cd frontend

npm install
npm run dev
# App opens at http://localhost:5173
```

---

## Testing Without the Frontend

FastAPI auto-generates a Swagger UI at `http://localhost:8000/docs`.

You can:
1. Click `POST /upload` → "Try it out" → upload a PDF
2. Click `POST /query` → "Try it out" → type a question → Execute

This is great for debugging the backend before touching the frontend.

You can also use curl:
```bash
# Upload
curl -X POST http://localhost:8000/upload \
  -F "file=@yourfile.pdf"

# Query
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the main argument?"}'
```

---

## Common Failure Modes to Know

| Problem | Cause | Fix |
|---|---|---|
| Answer ignores context | Prompt not explicit enough | Add "ONLY use context" instruction |
| Wrong chunks retrieved | chunk_size too large | Reduce to 300-400 chars |
| Duplicate retrieved chunks | No diversity in retrieval | Use MMR instead of similarity |
| LLM says "I don't know" too often | k too small | Increase k from 4 to 6-8 |
| Slow embedding on upload | CPU only | Use GPU or batch embeddings |
| ChromaDB errors on restart | Corrupted persist dir | Delete `./chroma_db` and re-ingest |

---

## What To Explore Next (Upgrades)

### Easy
- [ ] **Conversation history** — pass previous Q&A into context for multi-turn chat
- [ ] **File management** — list/delete ingested documents from the UI

### Intermediate
- [ ] **Hybrid search** — combine vector similarity + BM25 keyword search (better recall)
- [ ] **Re-ranking** — use a cross-encoder to re-score retrieved chunks for precision
- [ ] **Streaming responses** — stream LLM tokens to the frontend with `chain.stream()`

### Advanced
- [ ] **Evaluation** — use RAGAS framework to measure Faithfulness, Answer Relevancy, Context Precision
- [ ] **HyDE** (Hypothetical Document Embeddings) — embed a hypothetical answer, use that to search
- [ ] **Multi-vector retrieval** — store both chunk embeddings + document summary embeddings

---

## Talking Points for PBL Presentation

1. **Why RAG over fine-tuning?** — Fine-tuning is expensive, static, can't update.
   RAG is dynamic — add new documents anytime without retraining.

2. **Why local embeddings?** — Privacy (doc content never leaves the machine),
   cost (no embedding API calls), speed.

3. **Chunking is harder than it looks** — Wrong chunk size = wrong retrieval.
   Semantic chunking (splitting on meaning, not character count) is an active
   research area.

4. **The prompt is a first-class artifact** — Small prompt changes cause large
   answer quality differences. Prompt engineering is a real skill.

5. **RAG is not perfect** — If the answer spans multiple documents or requires
   reasoning across distant chunks, RAG still struggles. This is why
   GraphRAG (Microsoft, 2024) builds knowledge graphs on top.

---

## Key Papers

- **RAG original paper** — Lewis et al. (2020) — https://arxiv.org/abs/2005.11401
- **RAGAS evaluation** — Es et al. (2023) — https://arxiv.org/abs/2309.15217
- **HyDE** — Gao et al. (2022) — https://arxiv.org/abs/2212.10496
- **GraphRAG** — Edge et al. (2024) — https://arxiv.org/abs/2404.16130
