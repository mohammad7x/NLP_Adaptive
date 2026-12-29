"""A small, dependency-light BM25 (Okapi) index backed by an inverted index.

Defaults follow the paper: k1 = 1.2, b = 0.75, stemmed tokens.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np

from .text import tokenize


class BM25Index:
    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._n = 0
        self._avgdl = 1.0
        self._doc_len = np.zeros(0, dtype=np.float64)
        self._postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._idf: dict[str, float] = {}

    def __len__(self) -> int:
        return self._n

    def build(self, texts: list[str]) -> None:
        tmp: dict[str, tuple[list[int], list[int]]] = defaultdict(lambda: ([], []))
        lengths = np.zeros(len(texts), dtype=np.float64)
        for i, text in enumerate(texts):
            tokens = tokenize(text)
            lengths[i] = len(tokens)
            for term, tf in Counter(tokens).items():
                docs, tfs = tmp[term]
                docs.append(i)
                tfs.append(tf)

        self._n = len(texts)
        self._doc_len = lengths
        mean = float(lengths.mean()) if self._n else 0.0
        self._avgdl = mean if mean > 0 else 1.0
        self._postings = {
            term: (np.asarray(d, dtype=np.int64), np.asarray(f, dtype=np.float64))
            for term, (d, f) in tmp.items()
        }
        # Lucene-style idf: always positive.
        self._idf = {
            term: math.log(1.0 + (self._n - len(d) + 0.5) / (len(d) + 0.5))
            for term, (d, _) in self._postings.items()
        }

    def search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        """Return up to ``top_k`` (doc_index, score) pairs, best first. Only docs that
        share at least one term with the query are returned."""
        if self._n == 0:
            return []
        scores = np.zeros(self._n, dtype=np.float64)
        for term in tokenize(query):
            posting = self._postings.get(term)
            if posting is None:
                continue
            idx, tf = posting
            norm = self.k1 * (1.0 - self.b + self.b * self._doc_len[idx] / self._avgdl)
            scores[idx] += self._idf[term] * tf * (self.k1 + 1.0) / (tf + norm)

        matched = np.flatnonzero(scores > 0)
        if matched.size == 0:
            return []
        # primary key: -score, tie-break: lower doc index first (deterministic)
        order = matched[np.lexsort((matched, -scores[matched]))][:top_k]
        return [(int(i), float(scores[i])) for i in order]
