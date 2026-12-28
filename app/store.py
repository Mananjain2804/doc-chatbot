"""Reading files, splitting them into chunks, and storing them in ChromaDB."""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

import chromadb

from .config import settings


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class SentenceTransformerEmbedder:
    """Default embedder. Loads the model the first time it is used."""

    def __init__(self, model_name: str = settings.embed_model):
        self.model_name = model_name
        self._model = None

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        vectors = self._model.encode(list(texts), normalize_embeddings=True)
        return [v.tolist() for v in vectors]


@dataclass
class Chunk:
    text: str
    source: str
    index: int

    @property
    def id(self) -> str:
        digest = hashlib.sha1(f"{self.source}:{self.index}:{self.text}".encode()).hexdigest()
        return digest[:16]


def read_text(filename: str, data: bytes) -> str:
    """Return the plain text of a .pdf, .txt or .md file."""
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if suffix in {".txt", ".md"}:
        return data.decode("utf-8", errors="ignore")
    raise ValueError(f"Unsupported file type: {suffix} (use .pdf, .txt or .md)")


def chunk_text(text: str, source: str, size: int = settings.chunk_words,
               overlap: int = settings.chunk_overlap) -> list[Chunk]:
    """Split text into chunks of `size` words that overlap by `overlap` words."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    words = text.split()
    chunks, start, index = [], 0, 0
    while start < len(words):
        piece = " ".join(words[start:start + size])
        chunks.append(Chunk(text=piece, source=source, index=index))
        index += 1
        if start + size >= len(words):
            break
        start += size - overlap
    return chunks


class DocumentStore:
    """A ChromaDB collection plus the embedder used to fill and search it."""

    def __init__(self, embedder: Embedder | None = None, client=None,
                 collection: str = settings.collection):
        self.embedder = embedder or SentenceTransformerEmbedder()
        self.client = client or chromadb.PersistentClient(path=settings.db_dir)
        self.collection = self.client.get_or_create_collection(
            collection, metadata={"hnsw:space": "cosine"})

    def add_file(self, filename: str, data: bytes) -> int:
        chunks = chunk_text(read_text(filename, data), source=filename)
        if not chunks:
            return 0
        self.collection.upsert(
            ids=[c.id for c in chunks],
            documents=[c.text for c in chunks],
            embeddings=self.embedder.embed([c.text for c in chunks]),
            metadatas=[{"source": c.source, "chunk": c.index} for c in chunks],
        )
        return len(chunks)

    def search(self, question: str, k: int = settings.top_k) -> list[dict]:
        if self.collection.count() == 0:
            return []
        result = self.collection.query(
            query_embeddings=self.embedder.embed([question]),
            n_results=min(k, self.collection.count()),
        )
        hits = []
        for text, meta, dist in zip(result["documents"][0], result["metadatas"][0],
                                    result["distances"][0]):
            hits.append({"text": text, "source": meta["source"], "chunk": meta["chunk"],
                         "score": round(1 - dist, 4)})
        return hits

    def count(self) -> int:
        return self.collection.count()
