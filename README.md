# Document chatbot

Ask questions about your own documents and get answers that cite the exact passages they came from. Upload PDFs, text or Markdown files; the app splits them into chunks, embeds them, stores them in ChromaDB and answers with a small open model that is told to use only the retrieved passages.

**Stack:** FastAPI · ChromaDB · sentence-transformers (`all-MiniLM-L6-v2`) · Hugging Face Transformers (`Qwen2.5-1.5B-Instruct`) · plain HTML front end

## How it works

1. **Upload:** `/upload` reads each file (pypdf for PDFs), packs whole sentences into chunks of up to 200 words with up to 40 words of overlap and stores each chunk with its source and position.
2. **Retrieve:** `/ask` embeds the question and pulls the 4 most similar chunks (cosine similarity).
3. **Answer:** the chunks are numbered and passed to the model with an instruction to cite them as [1], [2] and to say "I don't know" when the answer isn't there. The response lists every source with its similarity score.

## Run it

You need Python 3.10 or newer. The first run downloads the embedding model (about 90 MB) and the answer model (about 3 GB).

```bash
python -m venv .venv
# Windows:            .venv\Scripts\activate
# macOS / Linux:      source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000, upload a document and ask a question about it.

**Slow laptop?** Start with `GENERATOR=none` (Windows: `set GENERATOR=none`) to skip the answer model; the app then returns the best-matching passage.

## Settings

| Variable | Default | What it does |
| --- | --- | --- |
| `GENERATOR` | `Qwen/Qwen2.5-1.5B-Instruct` | Answer model, or `none` |
| `EMBED_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model |
| `CHUNK_WORDS` / `CHUNK_OVERLAP` | `200` / `40` | Chunk size and overlap, in words |
| `TOP_K` | `4` | Passages retrieved per question |
| `DB_DIR` | `chroma_db` | Where ChromaDB stores data |

## Tests

```bash
pytest
```

The tests use a small stand-in embedder and skip the answer model, so they run in about a second without downloading anything.
