"""Index + the adaptive retrieve -> route -> rerank pipeline."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

from .bm25 import BM25Index
from .config import Settings
from .rerankers import Reranker
from .router import N_CLASSES, STRATEGIES, QueryRouter, choose


@dataclass(frozen=True)
class _Snapshot:
    bm25: BM25Index
    ids: tuple[str, ...]
    titles: tuple[str, ...]
    texts: tuple[str, ...]

    def full_text(self, i: int) -> str:
        return f"{self.titles[i]} {self.texts[i]}".strip()


class RagIndex:
    """Thread-safe in-memory document store with a lazily (re)built BM25 index."""

    def __init__(self) -> None:
        self._docs: dict[str, tuple[str, str]] = {}  # id -> (title, text)
        self._snapshot: _Snapshot | None = None
        self._lock = threading.RLock()
        self._counter = 0

    def __len__(self) -> int:
        return len(self._docs)

    def add(self, text: str, title: str = "", doc_id: str | None = None) -> str:
        with self._lock:
            if doc_id is None:
                self._counter += 1
                doc_id = f"doc-{self._counter}"
                while doc_id in self._docs:
                    self._counter += 1
                    doc_id = f"doc-{self._counter}"
            self._docs[doc_id] = (title, text)  # upsert
            self._snapshot = None
            return doc_id

    def clear(self) -> None:
        with self._lock:
            self._docs.clear()
            self._snapshot = None
            self._counter = 0

    def snapshot(self) -> _Snapshot:
        with self._lock:
            if self._snapshot is None:
                ids = tuple(self._docs)
                titles = tuple(self._docs[i][0] for i in ids)
                texts = tuple(self._docs[i][1] for i in ids)
                bm25 = BM25Index()
                bm25.build([f"{t} {x}".strip() for t, x in zip(titles, texts)])
                self._snapshot = _Snapshot(bm25, ids, titles, texts)
            return self._snapshot


@dataclass
class Hit:
    doc_id: str
    title: str
    text: str
    score: float
    bm25_score: float
    rank: int


@dataclass
class RouteInfo:
    strategy: str
    source: str  # "forced" | "router" | "default"
    probabilities: dict[str, float] | None = None
    confidence: float | None = None
    escalated: bool = False


@dataclass
class SearchOutcome:
    hits: list[Hit]
    route: RouteInfo
    timings_ms: dict[str, float] = field(default_factory=dict)
    candidate_count: int = 0
    bm25_top_score: float | None = None


class EmptyIndexError(RuntimeError):
    pass


class AdaptivePipeline:
    def __init__(
        self,
        index: RagIndex,
        rerankers: dict[str, Reranker],
        settings: Settings,
        router: QueryRouter | None = None,
    ) -> None:
        self.index = index
        self.rerankers = rerankers
        self.settings = settings
        self.router = router

    # ---- stages -------------------------------------------------------------------
    def _snapshot(self) -> _Snapshot:
        if len(self.index) == 0:
            raise EmptyIndexError("No documents indexed yet. POST /documents first.")
        return self.index.snapshot()

    def _retrieve(self, snap: _Snapshot, query: str) -> list[tuple[int, float]]:
        return snap.bm25.search(query, self.settings.top_k_retrieve)

    def _rerank(
        self, snap: _Snapshot, label: int, query: str, cands: list[tuple[int, float]]
    ) -> list[tuple[int, float, float]]:
        """-> [(doc_index, final_score, bm25_score)] best first. label 0 keeps BM25 order."""
        if label == 0 or not cands:
            return [(i, s, s) for i, s in cands]
        reranker = self.rerankers[STRATEGIES[label]]
        scores = reranker.score(query, [snap.full_text(i) for i, _ in cands])
        # stable sort: ties keep the BM25 order
        order = sorted(range(len(cands)), key=lambda p: (-scores[p], p))
        return [(cands[p][0], float(scores[p]), cands[p][1]) for p in order]

    def route(self, query: str, strategy: str = "auto") -> RouteInfo:
        if strategy != "auto":
            return RouteInfo(strategy=strategy, source="forced")
        if self.router is None:
            return RouteInfo(strategy=self.settings.default_strategy, source="default")
        probs = self.router.predict_proba(query)
        label, escalated = choose(probs, self.settings.min_confidence)
        return RouteInfo(
            strategy=STRATEGIES[label],
            source="router",
            probabilities={STRATEGIES[c]: round(probs[c], 6) for c in range(N_CLASSES)},
            confidence=round(max(probs), 6),
            escalated=escalated,
        )

    # ---- public API ---------------------------------------------------------------
    def search(self, query: str, top_k: int = 10, strategy: str = "auto") -> SearchOutcome:
        snap = self._snapshot()
        t0 = time.perf_counter()
        cands = self._retrieve(snap, query)
        t1 = time.perf_counter()
        route = self.route(query, strategy)
        t2 = time.perf_counter()
        ranked = self._rerank(snap, STRATEGIES.index(route.strategy), query, cands)[:top_k]
        t3 = time.perf_counter()

        hits = [
            Hit(snap.ids[i], snap.titles[i], snap.texts[i], score, bm25, rank)
            for rank, (i, score, bm25) in enumerate(ranked, start=1)
        ]
        return SearchOutcome(
            hits=hits,
            route=route,
            timings_ms={
                "bm25": (t1 - t0) * 1000,
                "route": (t2 - t1) * 1000,
                "rerank": (t3 - t2) * 1000,
                "total": (t3 - t0) * 1000,
            },
            candidate_count=len(cands),
            bm25_top_score=float(cands[0][1]) if cands else None,
        )

    def run_all(self, query: str, k: int = 10) -> tuple[list[list[tuple[str, float]]], list[float]]:
        """Run all three pipelines for one query.

        Returns (rankings, latencies_in_seconds), both indexed by class (0=bm25, 1=light,
        2=heavy). A reranking pipeline's latency = BM25 time + its own reranking time.
        """
        snap = self._snapshot()
        t0 = time.perf_counter()
        cands = self._retrieve(snap, query)
        t_bm25 = time.perf_counter() - t0

        rankings: list[list[tuple[str, float]]] = []
        latencies: list[float] = []
        for label in range(N_CLASSES):
            t = time.perf_counter()
            ranked = self._rerank(snap, label, query, cands)
            dt = time.perf_counter() - t
            rankings.append([(snap.ids[i], score) for i, score, _ in ranked[:k]])
            latencies.append(t_bm25 + (dt if label > 0 else 0.0))
        return rankings, latencies
