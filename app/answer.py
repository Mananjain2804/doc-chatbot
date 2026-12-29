"""Turning retrieved passages into an answer with numbered sources."""

from __future__ import annotations

from functools import lru_cache

import httpx

from .config import settings

SYSTEM_PROMPT = (
    "You answer questions using only the numbered passages provided. "
    "Cite passages like [1] or [2] after each claim. If the passages do not "
    "contain the answer, say you don't know. Do not use outside knowledge."
)


def build_prompt(question: str, hits: list[dict]) -> str:
    passages = "\n\n".join(f"[{i}] ({h['source']}) {h['text']}" for i, h in enumerate(hits, 1))
    return f"Passages:\n{passages}\n\nQuestion: {question}\nAnswer:"


class AnswerError(Exception):
    """The answer model failed. The message is safe to show to the user."""


# Loading the certificates takes most of a second of CPU time, so do it once.
ssl_context = lru_cache(httpx.create_ssl_context)


def ask_cloudflare(model: str, messages: list[dict]) -> str:
    """Run a chat model on Cloudflare Workers AI (OpenAI-compatible endpoint)."""
    if not (settings.cloudflare_account_id and settings.cloudflare_api_token):
        raise AnswerError("Set CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN to use a Cloudflare model.")
    # Reasoning models spend part of max_tokens thinking, so leave them room.
    body = {"model": model, "messages": messages, "temperature": 0, "max_tokens": 1024}
    if "gpt-oss" in model:
        body["reasoning_effort"] = "low"
    try:
        res = httpx.post(
            f"https://api.cloudflare.com/client/v4/accounts/{settings.cloudflare_account_id}/ai/v1/chat/completions",
            headers={"Authorization": f"Bearer {settings.cloudflare_api_token}"}, json=body, timeout=60,
            verify=ssl_context())
    except httpx.HTTPError as err:
        raise AnswerError(f"Couldn't reach Cloudflare ({type(err).__name__}).") from err
    if res.status_code in (401, 403):
        raise AnswerError("Cloudflare rejected the account ID or API token.")
    if res.status_code == 429:
        raise AnswerError("Cloudflare's usage limit was reached. The free daily allowance resets at 00:00 UTC.")
    if res.status_code != 200:
        raise AnswerError(f"Cloudflare returned an error (HTTP {res.status_code}).")
    try:
        text = res.json()["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError) as err:
        raise AnswerError("Cloudflare sent a reply in an unexpected format.") from err
    if not text or not text.strip():
        raise AnswerError("The model returned an empty answer.")
    return text.strip()


class Answerer:
    """Writes an answer with a local Hugging Face model or a Cloudflare one
    (@cf/...), or quotes the best passage when GENERATOR=none."""

    def __init__(self, model_name: str = settings.generator):
        self.model_name = model_name
        self._pipe = None

    def answer(self, question: str, hits: list[dict]) -> str:
        if not hits:
            return "I couldn't find anything about that in the uploaded documents."
        if self.model_name.lower() == "none":
            best = hits[0]
            return f"Most relevant passage [1] from {best['source']}: {best['text']}"
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(question, hits)},
        ]
        if self.model_name.startswith("@cf/"):
            return ask_cloudflare(self.model_name, messages)
        if self._pipe is None:
            import torch
            from transformers import pipeline

            # The models ship as bfloat16, which most CPUs run about 5x slower
            # than float32. float32 needs twice the memory (4 GB per billion weights),
            # so set GENERATOR_DTYPE=bfloat16 if a larger model doesn't fit.
            dtype = settings.generator_dtype or ("auto" if torch.cuda.is_available() else "float32")
            self._pipe = pipeline("text-generation", model=self.model_name, dtype=dtype)
        output = self._pipe(messages, max_new_tokens=settings.max_new_tokens, do_sample=False)
        return output[0]["generated_text"][-1]["content"].strip()
