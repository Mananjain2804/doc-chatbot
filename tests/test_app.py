"""Tests run without downloading any model: a tiny bag-of-words embedder
stands in for sentence-transformers, and GENERATOR=none skips the LLM."""

import hashlib
import json
from dataclasses import replace
import math
from pathlib import Path

import chromadb
import httpx
import pytest
from fastapi.testclient import TestClient

import app.answer as answer_module
from app.answer import Answerer, AnswerError, build_prompt
from app.main import app, get_answerer, get_store
from app.store import DocumentStore, chunk_text
from eval.run_eval import has_passage, is_refusal


class HashEmbedder:
    """Maps each word to one of 256 buckets; similar texts share buckets."""

    def embed(self, texts):
        vectors = []
        for text in texts:
            v = [0.0] * 256
            for word in text.lower().split():
                v[int(hashlib.md5(word.strip(".,?!").encode()).hexdigest(), 16) % 256] += 1
            norm = math.sqrt(sum(x * x for x in v)) or 1.0
            vectors.append([x / norm for x in v])
        return vectors


@pytest.fixture
def store():
    client = chromadb.EphemeralClient()
    name = "test_" + hashlib.md5(str(id(client)).encode()).hexdigest()[:8]
    return DocumentStore(embedder=HashEmbedder(), client=client, collection=name)


@pytest.fixture
def client(store):
    app.dependency_overrides[get_store] = lambda: store
    app.dependency_overrides[get_answerer] = lambda: Answerer(model_name="none")
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_chunking_overlaps_and_covers_all_words():
    words = [f"w{i}" for i in range(450)]
    chunks = chunk_text(" ".join(words), source="doc.txt", size=200, overlap=40)
    assert [len(c.text.split()) for c in chunks] == [200, 200, 130]
    assert chunks[1].text.split()[0] == "w160"          # 40-word overlap
    assert chunks[-1].text.split()[-1] == "w449"        # nothing dropped


def test_chunking_keeps_sentences_whole():
    sentences = [f"Sentence {i} has exactly\nseven words here." for i in range(20)]
    chunks = chunk_text(" ".join(sentences), source="x", size=30, overlap=10)
    whole = {" ".join(s.split()) for s in sentences}
    for c in chunks:
        assert len(c.text.split()) <= 30
        assert {s + "." for s in c.text.rstrip(".").split(". ")} <= whole
    assert whole == {s + "." for c in chunks for s in c.text.rstrip(".").split(". ")}   # nothing dropped
    assert chunks[1].text.startswith("Sentence 3 ")     # repeats one whole sentence


def test_chunking_rejects_bad_overlap():
    with pytest.raises(ValueError):
        chunk_text("a b c", source="x", size=10, overlap=10)


def test_search_finds_the_right_document(store):
    store.add_file("refunds.txt", b"Refunds are issued within 14 days of a return request.")
    store.add_file("shipping.txt", b"Orders ship from Bengaluru within two business days.")
    hits = store.search("How many days for refunds?", k=1)
    assert hits[0]["source"] == "refunds.txt"


def test_prompt_numbers_passages():
    prompt = build_prompt("Q?", [{"source": "a.txt", "text": "alpha"}, {"source": "b.txt", "text": "beta"}])
    assert "[1] (a.txt) alpha" in prompt and "[2] (b.txt) beta" in prompt


def test_api_upload_then_ask(client):
    files = [("files", ("faq.md", b"# FAQ\nThe clinic opens at 9 am and closes at 6 pm.", "text/markdown"))]
    up = client.post("/upload", files=files)
    assert up.status_code == 200 and up.json()["total_chunks"] == 1

    res = client.post("/ask", json={"question": "When does the clinic open?"})
    body = res.json()
    assert res.status_code == 200
    assert "9 am" in body["answer"]
    assert body["sources"][0]["source"] == "faq.md"


def test_api_rejects_unsupported_file(client):
    res = client.post("/upload", files=[("files", ("data.csv", b"a,b", "text/csv"))])
    assert res.status_code == 400


def test_ask_with_empty_store(client):
    res = client.post("/ask", json={"question": "Anything there?"})
    assert res.status_code == 200
    assert "couldn't find" in res.json()["answer"]


def test_eval_passages_are_exact_quotes():
    root = Path(__file__).parent.parent
    for name in ("questions.json", "questions_new.json"):
        for q in json.loads((root / "eval" / name).read_text(encoding="utf-8")):
            if q["expected_source"]:
                page = (root / "data" / q["expected_source"]).read_text(encoding="utf-8")
                assert q["passage"] in page, q["question"]


def test_eval_scoring():
    assert has_passage("a  b\nc", ["x a b c y"]) and not has_passage("a c", ["a b c"])
    assert is_refusal("I don't know.") and is_refusal("The passages do not mention a limit.")
    assert is_refusal("I don't have enough information to determine that.")
    assert not is_refusal("Certificates last about 3 months [1].")


HITS = [{"source": "a.txt", "text": "alpha"}]


@pytest.fixture
def cloudflare(monkeypatch):
    """A fake Cloudflare: set .reply, then read .sent."""
    class Fake:
        reply = httpx.Response(200, json={"choices": [{"message": {"content": " Yes [1]. "}}]})

        def post(self, url, **kwargs):
            self.sent = {"url": url, **kwargs}
            if isinstance(self.reply, Exception):
                raise self.reply
            return self.reply
    fake = Fake()
    monkeypatch.setattr(answer_module.httpx, "post", fake.post)
    monkeypatch.setattr(answer_module, "settings", replace(
        answer_module.settings, cloudflare_account_id="acc", cloudflare_api_token="test-token"))
    return fake


def test_cloudflare_request_and_answer(cloudflare):
    assert Answerer("@cf/openai/gpt-oss-20b").answer("Q?", HITS) == "Yes [1]."
    assert "/accounts/acc/ai/v1/chat/completions" in cloudflare.sent["url"]
    assert cloudflare.sent["headers"]["Authorization"] == "Bearer test-token"
    assert cloudflare.sent["json"]["messages"][1]["content"] == build_prompt("Q?", HITS)


@pytest.mark.parametrize("reply, message", [
    (httpx.Response(401), "rejected"), (httpx.Response(429), "limit"), (httpx.Response(500), "HTTP 500"),
    (httpx.Response(200, text="oops"), "unexpected"), (httpx.ConnectTimeout("x"), "reach"),
    (httpx.Response(200, json={"choices": [{"message": {"content": None}}]}), "empty"),
])
def test_cloudflare_errors_are_clear_and_hide_the_token(cloudflare, reply, message):
    cloudflare.reply = reply
    with pytest.raises(AnswerError, match=message) as err:
        Answerer("@cf/x").answer("Q?", HITS)
    assert "test-token" not in str(err.value) and "test-token" not in repr(answer_module.settings)


def test_cloudflare_error_reaches_the_page(client, store, monkeypatch):
    monkeypatch.setattr(answer_module, "settings", replace(answer_module.settings, cloudflare_api_token=""))
    app.dependency_overrides[get_answerer] = lambda: Answerer("@cf/x")
    store.add_file("a.txt", b"Some text to find.")
    res = client.post("/ask", json={"question": "What text?"})
    assert res.status_code == 502 and "CLOUDFLARE_API_TOKEN" in res.json()["detail"]
