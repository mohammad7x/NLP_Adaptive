"""Tokenisation shared by BM25, the lexical rerankers and the extractive generator."""

from __future__ import annotations

import re
import threading
from functools import lru_cache

import snowballstemmer

_WORD = re.compile(r"\w+", re.UNICODE)
_stemmer = snowballstemmer.stemmer("english")
_stem_lock = threading.Lock()  # snowballstemmer instances are not thread-safe


@lru_cache(maxsize=200_000)
def _stem(word: str) -> str:
    with _stem_lock:
        return _stemmer.stemWord(word)


def tokenize(text: str) -> list[str]:
    """Lower-case, split on word characters and apply the English Snowball stemmer."""
    return [_stem(w) for w in _WORD.findall(text.lower())]
