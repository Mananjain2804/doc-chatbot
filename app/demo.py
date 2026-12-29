"""Public demo mode (DEMO=1): no uploads, ready-made index, limited questions.

    python -m app.demo      # builds the index from data/ before the app starts
"""

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

from fastapi import HTTPException, Request

from .config import settings

# ponytail: counts live in memory, so a restart resets them. Cloudflare's own
# daily allowance is the hard stop; use a shared store if that isn't enough.
_counts: Counter = Counter()
_day = ""
_lock = Lock()


def visitor(request: Request) -> str:
    """The visitor's address as the host's proxy reports it. It can be faked, so
    the limit for all visitors together is the one that protects the allowance."""
    h = request.headers
    return (h.get("cf-connecting-ip") or h.get("x-forwarded-for", "").split(",")[0].strip()
            or (request.client.host if request.client else "unknown"))


def check_limit(request: Request) -> None:
    global _day
    who, today = visitor(request), datetime.now(timezone.utc).date().isoformat()
    with _lock:
        if today != _day:
            _counts.clear()
            _day = today
        if _counts["everyone"] >= settings.demo_daily_limit:
            raise HTTPException(429, "The demo has reached today's question limit. It resets at 00:00 UTC.")
        if _counts["ip", who] >= settings.demo_visitor_limit:
            raise HTTPException(429, "You've reached today's question limit for this demo. It resets at 00:00 UTC.")
        _counts["everyone"] += 1
        _counts["ip", who] += 1


if __name__ == "__main__":
    from .store import DocumentStore

    store = DocumentStore()
    for page in sorted((Path(__file__).parent.parent / "data").glob("*.md")):
        store.add_file(page.name, page.read_bytes())
    store.search("ready?")
    print(f"Indexed {store.count()} chunks")
