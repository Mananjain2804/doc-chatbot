"""Settings, read from environment variables so nothing is hard-coded."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Real environment variables win over the ones in .env.
load_dotenv(Path(__file__).parent.parent / ".env")


@dataclass(frozen=True)
class Settings:
    # Where ChromaDB keeps its files on disk.
    db_dir: str = os.getenv("DB_DIR", "chroma_db")
    collection: str = os.getenv("COLLECTION", "documents")
    # Sentence-transformers model used to embed chunks and questions, or "onnx"
    # for a build of all-MiniLM-L6-v2 that needs no PyTorch.
    embed_model: str = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    # Instruct model that writes the answer. On a slow computer, use the
    # smaller Qwen/Qwen2.5-0.5B-Instruct. A name that starts with @cf/ runs on
    # Cloudflare Workers AI instead of this computer. Set GENERATOR=none to
    # skip generation and return the best-matching passages instead.
    generator: str = os.getenv("GENERATOR", "Qwen/Qwen2.5-1.5B-Instruct")
    # Empty picks float32 on a CPU and the model's own format on a GPU.
    generator_dtype: str = os.getenv("GENERATOR_DTYPE", "")
    # Only for @cf/ models. repr=False keeps the token out of logs.
    cloudflare_account_id: str = os.getenv("CLOUDFLARE_ACCOUNT_ID", "")
    cloudflare_api_token: str = field(default=os.getenv("CLOUDFLARE_API_TOKEN", ""), repr=False)
    max_new_tokens: int = int(os.getenv("MAX_NEW_TOKENS", "256"))
    # Chunking: about 200 words per chunk with 40 words of overlap.
    chunk_words: int = int(os.getenv("CHUNK_WORDS", "200"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "40"))
    top_k: int = int(os.getenv("TOP_K", "4"))
    # Public demo: see app/demo.py.
    demo: bool = os.getenv("DEMO", "") == "1"
    demo_daily_limit: int = int(os.getenv("DEMO_DAILY_LIMIT", "200"))
    demo_visitor_limit: int = int(os.getenv("DEMO_VISITOR_LIMIT", "20"))


settings = Settings()
