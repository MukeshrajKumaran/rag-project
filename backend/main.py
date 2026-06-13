import os
import shutil
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from ingest import ingest_pdf
from chain import query_rag

app = FastAPI(title="RAG API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "./uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


class HistoryMessage(BaseModel):
    role: str   # "user" or "assistant"
    text: str

class QueryRequest(BaseModel):
    question: str
    history: list[HistoryMessage] = []   # optional, defaults to empty

class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]

class UploadResponse(BaseModel):
    status: str
    filename: str
    chunks_stored: int


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/upload", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted")

    temp_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(temp_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    result = ingest_pdf(temp_path)
    os.remove(temp_path)

    if result["status"] == "error":
        raise HTTPException(status_code=500, detail=result["message"])

    return UploadResponse(
        status="success",
        filename=result["filename"],
        chunks_stored=result["chunks_stored"]
    )


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    # Convert Pydantic models to plain dicts for chain.py
    history = [{"role": m.role, "text": m.text} for m in request.history]
    result = query_rag(request.question, history=history)
    return QueryResponse(**result)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
