# Document chatbot

Ask questions about your own documents and get an answer you can check.

A chatbot can sound just as sure when it's wrong. This one is told to answer only from the PDF, text or Markdown files you give it, and to say "I don't know" when they don't have the answer. It lists the passages it was given under every answer, so you can check it. I tested how well that works with 33 questions, and the results are below, including the misses.

**[Try the live demo](https://doc-chatbot-8qxc.onrender.com)**. It answers from ten pages of the [FastAPI documentation](https://github.com/fastapi/fastapi/tree/0.115.0/docs/en/docs). It runs on a free server that sleeps when nobody is using it, so the first page can take a minute or more to load.

![The app answering a question about Let's Encrypt certificates with gpt-oss-20b on Cloudflare, with its four sources](screenshot.png)

## Results at a glance

With `gpt-oss-20b`, the model used in the live demo:

| | Result |
| --- | --- |
| Questions the documents answer | 26 of 27 correct, none wrong, one "I don't know" |
| Questions the documents don't answer | 6 of 6 got "I don't know" |
| Time per answer | about 1 second |

What the tests showed:

- **The answer model mattered most.** With the same questions, passages and prompt, moving from a 0.5B to a 1.5B model took correct answers from 9 (graded by an AI) to 14 out of 17.
- **Smaller chunks made search worse.** I expected the opposite. With 100-word chunks, the exact passage came first for 8 of 17 questions, down from 14.
- **Everyday wording is harder to search.** The right page was always found, but the exact passage came first for only 3 of 10 questions.

[Evaluation](#evaluation) has the full tables, how the answers were graded, and what the comparisons can't show.

**Stack:** FastAPI, ChromaDB, sentence-transformers (`all-MiniLM-L6-v2`), Hugging Face Transformers (`Qwen2.5-1.5B-Instruct`) or Cloudflare Workers AI (`gpt-oss-20b`), plain HTML

## How it works

1. **Upload:** `/upload` reads each file and packs whole sentences into chunks of up to 200 words. Each chunk repeats up to 40 words from the end of the one before. The chunks are embedded and stored in ChromaDB.
2. **Retrieve:** `/ask` embeds the question and finds the 4 most similar chunks by cosine similarity.
3. **Answer:** the model gets those chunks, numbered, and is told to use only them. The response includes every chunk's source and similarity score.

## Run it

You need Python 3.10 or newer. The first run downloads the embedding model (about 90 MB) and the answer model (about 3 GB, not needed if you use Cloudflare).

```bash
python -m venv .venv
# Windows:            .venv\Scripts\activate
# macOS / Linux:      source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000, upload the files in `data/` and ask "How long do Let's Encrypt certificates last?".

### Use a hosted model instead (Cloudflare Workers AI)

A free Cloudflare account includes a [daily allowance](https://developers.cloudflare.com/workers-ai/platform/pricing/), so the answer model doesn't have to run on your computer. `gpt-oss-20b` answered in about 1 second and had the best [test results](#answers-the-hosted-model).

1. In the Cloudflare dashboard, open **Workers AI**, choose **Use REST API** and create a Workers AI API token. Copy the token and the account ID.
2. Copy `.env.example` to `.env` and fill in both values. `.env` is in `.gitignore`; never commit it.
3. Start the app as usual.

Any `GENERATOR` name that starts with `@cf/` runs on Cloudflare. **Your question and the retrieved passages are then sent to Cloudflare**, which says it [doesn't train on them or keep them](https://developers.cloudflare.com/workers-ai/platform/data-usage/). Searching still happens on your computer.

### On a slow computer

Set one of these before starting the app (PowerShell: `$env:NAME="value"`, cmd: `set NAME=value`, macOS / Linux: `export NAME=value`):

- **Smaller model:** `GENERATOR=Qwen/Qwen2.5-0.5B-Instruct`. A 1 GB download and much faster, but noticeably less accurate (see [Evaluation](#evaluation)).
- **Less memory:** `GENERATOR_DTYPE=bfloat16`. Halves what the answer model needs, but is several times slower on most CPUs.
- **No answer model:** `GENERATOR=none`. Returns the best-matching passage instead of a written answer.

### Host a public demo

`DEMO=1` makes the app safe to share: uploads are switched off, it answers only from the pages in `data/`, and questions are limited per visitor and per day. [render.yaml](render.yaml) sets this up on [Render's free plan](https://render.com/docs/free) with a Cloudflare model. You type the Cloudflare account ID and token into Render when it asks for them.

To try the demo on your own computer, set up `.env` for Cloudflare as above, then set `DEMO=1`, `EMBED_MODEL=onnx` and `DB_DIR=demo_db`, and run:

```bash
pip install -r requirements-demo.txt
python -m app.demo                   # builds the index
uvicorn app.main:app
```

`EMBED_MODEL=onnx` runs the same search model without PyTorch, to fit in 512 MB of memory. On all 27 answerable questions it found the same 4 passages.

## Settings

Set these as environment variables or in a `.env` file.

| Variable | Default | What it does |
| --- | --- | --- |
| `GENERATOR` | `Qwen/Qwen2.5-1.5B-Instruct` | Answer model: a Hugging Face name, a Cloudflare name starting with `@cf/`, or `none` |
| `CLOUDFLARE_ACCOUNT_ID` / `CLOUDFLARE_API_TOKEN` | none | Needed for `@cf/` models |
| `GENERATOR_DTYPE` | `float32` on a CPU | Set `bfloat16` to halve the memory; on most CPUs it is several times slower |
| `EMBED_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model, or `onnx` for the same one without PyTorch |
| `CHUNK_WORDS` / `CHUNK_OVERLAP` | `200` / `40` | Largest chunk and overlap, in words |
| `TOP_K` | `4` | Passages retrieved per question |
| `DB_DIR` | `chroma_db` | Where ChromaDB stores data |
| `DEMO` | off | Set `1` for a [public demo](#host-a-public-demo) |
| `DEMO_VISITOR_LIMIT` / `DEMO_DAILY_LIMIT` | `20` / `200` | Questions a day in the demo, per visitor and in total |

## Evaluation

There are two sets of questions. Each answerable question comes with the exact passage that answers it.

- `eval/questions.json`: 20 questions, worded close to the documents. 17 are answerable and 3 are not. Settings are chosen using this set.
- `eval/questions_new.json`: 13 questions in everyday wording. 10 are answerable and 3 are not. Nothing is tuned on this set. It was written before the chunking change below and run only after that change was final.

```bash
python -m eval.run_eval              # retrieval only
python -m eval.run_eval --questions eval/questions_new.json
python -m eval.run_eval --answers    # also runs the answer model (slow on a CPU)
```

### Retrieval: whole sentences

The first version cut the text every 200 words, so 66 of its 68 chunks started or ended in the middle of a sentence. Chunks now hold whole sentences, and none of the 66 are cut.

| Questions | Chunks | Right page, top 4 | Exact passage, top 4 | Exact passage, top 1 |
| --- | --- | --- | --- | --- |
| Original 17 | cut every 200 words | 17/17 | 16/17 | 14/17 |
| Original 17 | **whole sentences** | 17/17 | **16/17** | **13/17** |
| Everyday 10 | cut every 200 words | 10/10 | 7/10 | 4/10 |
| Everyday 10 | **whole sentences** | 10/10 | **8/10** | **3/10** |

The passages are easier to read, but search didn't clearly get better or worse: each difference is one question. Everyday wording is harder. The right page is always found, but the exact passage is rarely the top result.

### Retrieval: smaller chunks

Tested on the original 17 questions, before the whole-sentence change. The embedding model reads only 256 tokens and most chunks are longer, so I expected 100-word chunks to do better. They did worse, and I kept 200.

| Chunk size / overlap | Right page, top 4 | Exact passage, top 4 | Exact passage, top 1 |
| --- | --- | --- | --- |
| **200 / 40 (kept)** | 17/17 | **16/17** | **14/17** |
| 100 / 20 | 17/17 | 15/17 | 8/17 |

### Answers: does a larger model help?

Yes, a lot. These answers are for the original 20 questions, from before the whole-sentence change. Both models got the same questions, the same retrieved passages and the same prompt; the prompt was not changed between the runs. The number format did differ: `float32` for the small model and `bfloat16` for the larger one, to fit it in memory.

Each answer was compared with the expected one. The [grading sheet](eval/results/grading.md) has the 1.5B model's answers and grades. The 0.5B grades were given by an AI assistant and not reviewed. Every answer from both models is in [eval/results](eval/results).

| Answer model | Correct | Incomplete | Wrong | Said "I don't know" when it should |
| --- | --- | --- | --- | --- |
| Qwen2.5-0.5B (AI-graded) | 9/17 | 3/17 | 5/17 | 0/3 |
| **Qwen2.5-1.5B (default)** | **14/17** | 1/17 | 2/17 | **3/3** |

### Answers: the hosted model

`gpt-oss-20b` on Cloudflare, run once on each set with the current whole-sentence chunks. Every answer and grade is in [its grading sheet](eval/results/grading-gpt-oss-20b.md).

| Questions | Correct | Wrong | Said "I don't know" but the answer was there | Said "I don't know" when it should | Seconds per answer |
| --- | --- | --- | --- | --- | --- |
| Original 20 | 16/17 | 0/17 | 1/17 | 3/3 | about 1, slowest 2 |
| Everyday 13 | 10/10 | 0/10 | 0/10 | 3/3 | about 1, slowest 2 |

The one miss was a search miss: the passage that names Celery wasn't among the 4 the model was given.

This isn't a like-for-like comparison with the table above. The instructions are the same, but the local models ran on the older chunks. `gpt-oss-20b` also reasons before it answers (set to low) and has a longer output limit. The local models haven't been run on the everyday questions.

### Speed and memory

Measured on a laptop with an Intel i7-13620H, 16 GB of memory and no graphics card. Loading time is not included. Memory is the most the whole app process used, including about 0.5 GB for search.

| Answer model | Seconds per answer | Peak memory | Questions timed |
| --- | --- | --- | --- |
| Qwen2.5-0.5B, `float32` | about 5 | 2.7 GB | 5 |
| Qwen2.5-1.5B, `bfloat16` | about 190 | 3.6 GB | 2 |
| Qwen2.5-1.5B, `float32` (default) | about 30 | 6.7 GB | 5 |
| gpt-oss-20b on Cloudflare | about 1 | runs on Cloudflare | 33 |

The laptop was short of free memory during both 1.5B runs, which may have slowed them down. Use the 1.5B default only if about 7 GB of memory is free; otherwise pick one of the options in [On a slow computer](#on-a-slow-computer).

## Limitations

- Don't trust an answer without reading the passages listed under it. The 0.5B model makes things up when the documents don't have the answer.
- The Qwen models don't reliably add the [1], [2] citations they are asked for. `gpt-oss-20b` usually does, but not always.
- `gpt-oss-20b` sometimes adds details that aren't in the passages.
- The FastAPI pages pull their code samples in from other files, so the chatbot can't see that code.
- 33 questions is a small test, and only 6 of them check for "I don't know".

## What I'd improve next

- **Search ranking:** re-order the passages with a second model, so the exact passage comes first more often. The one missed answer was a search miss.
- **Code samples:** pull in the code that the FastAPI pages link to, so the chatbot can answer questions about it.
- **A bigger test:** add more questions, especially ones the documents can't answer.

## Tests

```bash
pytest
```

The tests use a small stand-in embedder and skip the answer model, so they take a few seconds and download nothing.

## Credits

The pages in `data/` are from the FastAPI documentation, version 0.115.0, copyright (c) 2018 Sebastián Ramírez, used under the MIT License. See [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).
