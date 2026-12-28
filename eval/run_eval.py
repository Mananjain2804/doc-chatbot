"""Measure retrieval, and optionally whether the model admits it doesn't know.

Usage:
    python -m eval.run_eval --docs data --questions eval/questions.json --k 4
    python -m eval.run_eval --answers     # also runs the answer model (slow)

Each question has an expected_source and an exact passage from that page, or
null for both when the documents don't contain the answer. Change CHUNK_WORDS,
CHUNK_OVERLAP or EMBED_MODEL in the environment to compare settings.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from statistics import median

import chromadb

from app.answer import Answerer
from app.config import settings
from app.store import DocumentStore

# ponytail: wording match, not a judge model. Read the printed answers too.
REFUSAL = re.compile(r"(don't|do not|doesn't|does not|cannot|can't|not)\s+(\w+\s+){0,3}?"
                     r"(know|contain|mention|provide|specif\w+|answer)|no information|not? (have )?enough information|n't have enough information", re.I)


def is_refusal(answer: str) -> bool:
    return bool(REFUSAL.search(answer.replace("\u2019", "'")))


def has_passage(passage: str, texts: list[str]) -> bool:
    """Chunks have their whitespace collapsed, so collapse the passage's too."""
    return any(" ".join(passage.split()) in t for t in texts)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs", default="data")
    parser.add_argument("--questions", default="eval/questions.json")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--answers", action="store_true")
    args = parser.parse_args()

    store = DocumentStore(client=chromadb.EphemeralClient(), collection="eval")
    for path in sorted(Path(args.docs).iterdir()):
        if path.suffix.lower() in {".pdf", ".txt", ".md"}:
            store.add_file(path.name, path.read_bytes())
    print(f"{store.count()} chunks of {settings.chunk_words} words, overlap {settings.chunk_overlap}\n")

    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    answerer = Answerer() if args.answers else None
    n = {True: 0, False: 0}         # answerable / unanswerable
    refused = {True: 0, False: 0}
    pages = passages = 0
    seconds = []
    if answerer:                    # load the model first, so it isn't timed
        answerer.answer("Ready?", [{"source": "x", "text": "Yes."}])
    for q in questions:
        hits = store.search(q["question"], k=args.k)
        answerable = q["expected_source"] is not None
        n[answerable] += 1
        if answerable:
            page = q["expected_source"] in [h["source"] for h in hits]
            passage = has_passage(q["passage"], [h["text"] for h in hits])
            pages += page
            passages += passage
            print(f"page {'HIT ' if page else 'MISS'}  passage {'HIT ' if passage else 'MISS'}  {q['question']}")
        else:
            print(f"(not in the documents)  {q['question']}")
        if answerer:
            start = time.perf_counter()
            answer = answerer.answer(q["question"], hits)
            seconds.append(time.perf_counter() - start)
            refused[answerable] += is_refusal(answer)
            print(f"    refused={is_refusal(answer)}  {seconds[-1]:.0f}s  {answer!r}", flush=True)

    print(f"\nPage hit rate @ {args.k}:    {pages}/{n[True]} = {pages / n[True]:.0%}")
    print(f"Passage hit rate @ {args.k}: {passages}/{n[True]} = {passages / n[True]:.0%}")
    if answerer:
        print(f"Seconds per answer: median {median(seconds):.0f}, slowest {max(seconds):.0f}")
        print(f"Said it doesn't know, unanswerable questions: {refused[False]}/{n[False]} (higher is better)")
        print(f"Said it doesn't know, answerable questions:   {refused[True]}/{n[True]} (lower is better)")


if __name__ == "__main__":
    main()
