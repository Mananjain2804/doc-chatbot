"""Turning retrieved passages into an answer with numbered sources."""

from __future__ import annotations

from .config import settings

SYSTEM_PROMPT = (
    "You answer questions using only the numbered passages provided. "
    "Cite passages like [1] or [2] after each claim. If the passages do not "
    "contain the answer, say you don't know. Do not use outside knowledge."
)


def build_prompt(question: str, hits: list[dict]) -> str:
    passages = "\n\n".join(f"[{i}] ({h['source']}) {h['text']}" for i, h in enumerate(hits, 1))
    return f"Passages:\n{passages}\n\nQuestion: {question}\nAnswer:"


class Answerer:
    """Writes an answer with a small Hugging Face model, or quotes passages
    directly when GENERATOR=none (useful on slow laptops and in tests)."""

    def __init__(self, model_name: str = settings.generator):
        self.model_name = model_name
        self._pipe = None

    def answer(self, question: str, hits: list[dict]) -> str:
        if not hits:
            return "I couldn't find anything about that in the uploaded documents."
        if self.model_name.lower() == "none":
            best = hits[0]
            return f"Most relevant passage [1] from {best['source']}: {best['text']}"
        if self._pipe is None:
            import torch
            from transformers import pipeline

            # The models ship as bfloat16, which most CPUs run about 5x slower
            # than float32. float32 needs twice the memory (4 GB per billion weights),
            # so set GENERATOR_DTYPE=bfloat16 if a larger model doesn't fit.
            dtype = settings.generator_dtype or ("auto" if torch.cuda.is_available() else "float32")
            self._pipe = pipeline("text-generation", model=self.model_name, dtype=dtype)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(question, hits)},
        ]
        output = self._pipe(messages, max_new_tokens=settings.max_new_tokens, do_sample=False)
        return output[0]["generated_text"][-1]["content"].strip()
