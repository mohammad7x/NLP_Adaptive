"""Answer generation (the "G" in RAG).

* ``OpenAICompatGenerator`` - any OpenAI-compatible ``/chat/completions`` endpoint
  (OpenAI, vLLM, Ollama, LM Studio, ...), configured with LLM_BASE_URL / LLM_API_KEY / LLM_MODEL.
* ``ExtractiveGenerator``   - no-LLM fallback: returns the context sentences that best match
  the query, with citations. Lets the whole API work without any API key.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Protocol

import httpx

from .config import Settings
from .text import tokenize

SYSTEM_PROMPT = (
    "You answer questions using ONLY the numbered context passages. "
    "Cite passages like [1] or [2]. If the context does not contain the answer, say you don't know."
)
_MAX_CHARS_PER_PASSAGE = 1500
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


class Generator(Protocol):
    name: str

    def generate(self, query: str, passages: Sequence[str]) -> str: ...


class ExtractiveGenerator:
    name = "extractive"

    def __init__(self, max_sentences: int = 3) -> None:
        self.max_sentences = max_sentences

    def generate(self, query: str, passages: Sequence[str]) -> str:
        q_terms = set(tokenize(query))
        scored: list[tuple[float, int, int, str]] = []
        for p_idx, passage in enumerate(passages, start=1):
            for s_idx, sent in enumerate(_SENTENCE.split(passage.strip())):
                if len(sent.split()) < 4:  # skips titles / fragments
                    continue
                overlap = len(q_terms & set(tokenize(sent)))
                if overlap:
                    # earlier passages win ties (they are ranked higher)
                    scored.append((overlap / (1 + 0.1 * s_idx), -p_idx, s_idx, f"{sent.strip()} [{p_idx}]"))
        if not scored:
            return "I could not find an answer in the retrieved documents."
        scored.sort(reverse=True)
        return " ".join(item[3] for item in scored[: self.max_sentences])


class OpenAICompatGenerator:
    name = "openai-compatible"

    def __init__(
        self, base_url: str, api_key: str | None, model: str, timeout: float = 60.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._model = model
        self._client = httpx.Client(base_url=base_url.rstrip("/"), headers=headers, timeout=timeout, transport=transport)

    def generate(self, query: str, passages: Sequence[str]) -> str:
        context = "\n\n".join(f"[{i}] {p[:_MAX_CHARS_PER_PASSAGE]}" for i, p in enumerate(passages, start=1))
        response = self._client.post(
            "/chat/completions",
            json={
                "model": self._model,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
                ],
            },
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].strip()


def build_generator(settings: Settings) -> Generator:
    if settings.llm_base_url:
        return OpenAICompatGenerator(settings.llm_base_url, settings.llm_api_key, settings.llm_model, settings.llm_timeout)
    return ExtractiveGenerator()
