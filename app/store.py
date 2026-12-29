"""Reading files, splitting them into chunks, and storing them in ChromaDB."""

from __future__ import annotations

import hashlib
import io
import re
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


# A new unit starts at a blank line, a heading, a list item, a code fence, or
# after a sentence ends. A single line break doesn't count: PDFs wrap mid-sentence.
# ponytail: regex, not an NLP sentence splitter; "Dr. Smith" would split.
UNIT_BREAK = re.compile(r"""
    \n\s*\n | \n(?=\s*(?:\#{1,6}\s|[*+-]\s|\d+[.)]\s|```|/{3,}))
    | (?:(?<=[.!?])|(?<=[.!?][*"')\]]))(?<![Ee]\.g\.)(?<![Ii]\.e\.)(?<!\b\d\.)\s+(?=[A-Z"'(\[*`])
""", re.VERBOSE)


def split_units(text: str) -> list[str]:
    """Sentences, headings, list items and code lines, whitespace collapsed."""
    return [u for u in (" ".join(part.split()) for part in UNIT_BREAK.split(text)) if u]


def chunk_text(text: str, source: str, size: int = settings.chunk_words,
               overlap: int = settings.chunk_overlap) -> list[Chunk]:
    """Pack whole sentences into chunks of up to `size` words. Each chunk repeats
    the last whole sentences of the one before, up to `overlap` words. Only a
    single sentence longer than `size` is cut."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    pieces: list[str] = []
    current: list[str] = []         # units in the chunk being built

    def words(units: list[str]) -> int:
        return sum(len(u.split()) for u in units)

    for unit in split_units(text):
        w = unit.split()
        if len(w) > size:
            if current:
                pieces.append(" ".join(current))
                current = []
            starts = range(0, len(w) - overlap, size - overlap)
            pieces += [" ".join(w[k:k + size]) for k in starts]
            continue
        if current and words(current) + len(w) > size:
            pieces.append(" ".join(current))
            while current and (words(current) > overlap or words(current) + len(w) > size):
                current.pop(0)
        current.append(unit)
    if current:
        pieces.append(" ".join(current))
    return [Chunk(text=t, source=source, index=n) for n, t in enumerate(pieces)]


class OnnxEmbedder:
    """The same all-MiniLM-L6-v2 through ChromaDB's ONNX build: no PyTorch and
    less than half the memory. Kept in the project folder so a host's build step can fetch it."""

    def __init__(self):
        self._model = None

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if self._model is None:
            import onnxruntime
            from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2

            folder = Path(__file__).parent.parent / ".onnx"
            self._model = ONNXMiniLM_L6_V2()
            self._model.DOWNLOAD_PATH = folder
            self._model._download_model_if_not_exists()
            # One thread: by default the others keep spinning after each search and
            # use seconds of CPU time, which a small free host doesn't have.
            options = onnxruntime.SessionOptions()
            options.intra_op_num_threads = options.inter_op_num_threads = 1
            self._model.model = onnxruntime.InferenceSession(
                folder / "onnx" / "model.onnx", options, providers=["CPUExecutionProvider"])
            # ChromaDB pads every text to 256 tokens, which makes a short question
            # as slow as a full page. One text at a time needs no padding.
            self._model.tokenizer.no_padding()
        return [[float(x) for x in self._model([text])[0]] for text in texts]


class DocumentStore:
    """A ChromaDB collection plus the embedder used to fill and search it."""

    def __init__(self, embedder: Embedder | None = None, client=None,
                 collection: str = settings.collection):
        self.embedder = embedder or (OnnxEmbedder() if settings.embed_model == "onnx" else SentenceTransformerEmbedder())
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
