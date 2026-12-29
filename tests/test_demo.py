"""Demo mode is chosen when the app is imported, so import a fresh copy with DEMO=1."""

import importlib
import sys

import chromadb
import pytest
from fastapi.testclient import TestClient

from tests.test_app import HashEmbedder


@pytest.fixture
def demo(monkeypatch):
    for name, value in {"DEMO": "1", "GENERATOR": "none", "DEMO_VISITOR_LIMIT": "2", "DEMO_DAILY_LIMIT": "3"}.items():
        monkeypatch.setenv(name, value)
    for name in [m for m in sys.modules if m == "app" or m.startswith("app.")]:
        monkeypatch.delitem(sys.modules, name)
    main = importlib.import_module("app.main")
    store = sys.modules["app.store"].DocumentStore(
        embedder=HashEmbedder(), client=chromadb.EphemeralClient(), collection="demo-test")
    for i in range(8):
        store.add_file(f"{i}.txt", b"The clinic opens at 9 am.")
    main.app.dependency_overrides[main.get_store] = lambda: store
    return TestClient(main.app)


def ask(client, ip, **extra):
    return client.post("/ask", json={"question": "When does it open?", **extra}, headers={"CF-Connecting-IP": ip})


def test_demo_has_no_uploads(demo):
    assert '<body class="demo">' in demo.get("/").text
    assert demo.post("/upload", files=[("files", ("a.txt", b"spam", "text/plain"))]).status_code in (404, 405)


def test_demo_limits_questions(demo):
    first = ask(demo, "1.1.1.1", top_k=10)
    assert first.status_code == 200 and len(first.json()["sources"]) == 4     # can't ask for more passages
    assert ask(demo, "1.1.1.1").status_code == 200
    assert "You've reached" in ask(demo, "1.1.1.1").json()["detail"]          # per visitor
    assert ask(demo, "2.2.2.2").status_code == 200
    blocked = ask(demo, "3.3.3.3")                                            # everyone together
    assert blocked.status_code == 429 and "The demo has reached" in blocked.json()["detail"]


def test_normal_mode_is_unchanged():
    from app.main import app
    page = TestClient(app).get("/").text
    assert "<body>" in page and any(getattr(r, "path", "") == "/upload" for r in app.routes)
