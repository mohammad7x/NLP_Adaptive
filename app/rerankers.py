"""Rerankers: the "light" and "heavy" options the router chooses between.

Two backends:
  * ``cross-encoder`` - the paper's models (MiniLM-L6 and BGE-reranker-v2-m3) through
    sentence-transformers. Needs ``requirements-models.txt`` and model downloads.
  * ``lexical`` - dependency-light stand-ins built on scikit-learn so the service and the
    tests run anywhere. They are NOT neural rerankers: use them to try the pipeline,
    not to reproduce the paper's numbers.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from typing import Protocol

from sklearn.feature_extraction.text import TfidfVectorizer

from .config import Settings
from .text import tokenize


class Reranker(Protocol):
    name: str

    def score(self, query: str, docs: Sequence[str]) -> list[float]:
        """One relevance score per document (higher = more relevant)."""
        ...


def _cosine_to_last(matrix) -> list[float]:
    """Cosine similarity of every row to the last row (rows are L2-normalised)."""
    return (matrix[:-1] @ matrix[-1].T).toarray().ravel().tolist()


class LexicalLightReranker:
    """Stemmed TF-IDF cosine, fitted on the candidate set. Cheap."""

    name = "lexical-light"

    def score(self, query: str, docs: Sequence[str]) -> list[float]:
        if not docs:
            return []
        vec = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None, sublinear_tf=True)
        try:
            matrix = vec.fit_transform([*docs, query])
        except ValueError:  # empty vocabulary
            return [0.0] * len(docs)
        return _cosine_to_last(matrix)


class LexicalHeavyReranker:
    """Word 1-2-gram TF-IDF + character 3-5-gram TF-IDF + query-bigram overlap. Slower."""

    name = "lexical-heavy"

    def score(self, query: str, docs: Sequence[str]) -> list[float]:
        if not docs:
            return []
        corpus = [*docs, query]
        try:
            word = TfidfVectorizer(
                tokenizer=tokenize, lowercase=False, token_pattern=None,
                ngram_range=(1, 2), sublinear_tf=True,
            ).fit_transform(corpus)
            char = TfidfVectorizer(
                analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True,
            ).fit_transform(corpus)
        except ValueError:
            return [0.0] * len(docs)

        word_sim = _cosine_to_last(word)
        char_sim = _cosine_to_last(char)

        q_tokens = tokenize(query)
        q_bigrams = set(zip(q_tokens, q_tokens[1:]))
        overlaps = []
        for doc in docs:
            d_tokens = tokenize(doc)
            d_bigrams = set(zip(d_tokens, d_tokens[1:]))
            overlaps.append(len(q_bigrams & d_bigrams) / len(q_bigrams) if q_bigrams else 0.0)

        return [0.5 * w + 0.3 * c + 0.2 * o for w, c, o in zip(word_sim, char_sim, overlaps)]


class CrossEncoderReranker:
    """sentence-transformers CrossEncoder, loaded lazily on first use.

    NOTE: not exercised in the authoring sandbox (no model downloads there).
    """

    def __init__(self, model_name: str, device: str | None = None, batch_size: int = 50, max_length: int = 512, fp16: bool = False):
        self.name = model_name
        self._device = device
        self._batch_size = batch_size
        self._max_length = max_length
        self._fp16 = fp16
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import CrossEncoder  # lazy, heavy import

                    self._model = CrossEncoder(self._model_name_or_path(), device=self._device, max_length=self._max_length)
                    if self._fp16:
                        self._model.model.half()
        return self._model

    def _model_name_or_path(self) -> str:
        return self.name

    def score(self, query: str, docs: Sequence[str]) -> list[float]:
        if not docs:
            return []
        model = self._load()
        scores = model.predict([(query, d) for d in docs], batch_size=self._batch_size, show_progress_bar=False)
        return [float(s) for s in scores]


def build_rerankers(settings: Settings) -> dict[str, Reranker]:
    """Return {"light": ..., "heavy": ...} for the configured backend."""
    backend = settings.reranker_backend
    if backend == "lexical":
        return {"light": LexicalLightReranker(), "heavy": LexicalHeavyReranker()}
    if backend == "cross-encoder":
        return {
            "light": CrossEncoderReranker(
                settings.light_model,
                settings.device,
                batch_size=settings.reranker_batch_size,
                max_length=settings.reranker_max_length,
                fp16=settings.reranker_fp16,
            ),
            "heavy": CrossEncoderReranker(
                settings.heavy_model,
                settings.device,
                batch_size=settings.reranker_batch_size,
                max_length=settings.reranker_max_length,
                fp16=settings.reranker_fp16,
            ),
        }
    raise ValueError(f"Unknown RERANKER_BACKEND {backend!r} (use 'lexical' or 'cross-encoder')")
