"""FastAPI app: upload documents, then ask questions about them."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .answer import Answerer, AnswerError
from .config import settings
from .store import DocumentStore

app = FastAPI(title="Document chatbot", version="0.1.0")
STATIC = Path(__file__).parent / "static"


@lru_cache
def get_store() -> DocumentStore:
    return DocumentStore()


@lru_cache
def get_answerer() -> Answerer:
    return Answerer()


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    top_k: int = Field(default=settings.top_k, ge=1, le=10)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health(store: DocumentStore = Depends(get_store)):
    return {"status": "ok", "chunks": store.count()}


@app.post("/upload")
async def upload(files: list[UploadFile] = File(...), store: DocumentStore = Depends(get_store)):
    added = {}
    for f in files:
        try:
            added[f.filename] = store.add_file(f.filename, await f.read())
        except ValueError as err:
            raise HTTPException(status_code=400, detail=str(err)) from err
    return {"added_chunks": added, "total_chunks": store.count()}


@app.post("/ask")
def ask(q: Question, store: DocumentStore = Depends(get_store),
        answerer: Answerer = Depends(get_answerer)):
    hits = store.search(q.question, k=q.top_k)
    try:
        answer = answerer.answer(q.question, hits)
    except AnswerError as err:
        raise HTTPException(status_code=502, detail=str(err)) from err
    return {
        "answer": answer,
        "sources": [{"n": i, "source": h["source"], "chunk": h["chunk"], "score": h["score"],
                     "preview": h["text"][:200]} for i, h in enumerate(hits, 1)],
    }
