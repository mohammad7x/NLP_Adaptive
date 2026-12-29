"""Ranking metrics and the paper's effectiveness / utility definitions.

    eff_m(q)  = 1/2 * nDCG@10 + 1/2 * MRR@10
    util_m(q) = (1 - lambda) * eff_m(q) + lambda * (1 - lat_m(q) / max_j lat_j(q))

Latency is normalised *per query* against the slowest strategy for that query
(this follows the paper; the public labeling repo normalises by dataset-level means).
nDCG uses the exponential gain 2^rel - 1, like the public labeling repo.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

Ranking = Sequence[tuple[str, float]]  # (doc_id, score), best first


def ndcg_at_k(ranking: Ranking, qrels: dict[str, int], k: int = 10) -> float:
    dcg = 0.0
    for rank, (doc_id, _) in enumerate(ranking[:k], start=1):
        rel = qrels.get(doc_id, 0)
        if rel > 0:
            dcg += (2**rel - 1) / math.log2(rank + 1)
    ideal = sorted((r for r in qrels.values() if r > 0), reverse=True)
    idcg = sum((2**rel - 1) / math.log2(rank + 1) for rank, rel in enumerate(ideal[:k], start=1))
    return dcg / idcg if idcg > 0 else 0.0


def mrr_at_k(ranking: Ranking, qrels: dict[str, int], k: int = 10) -> float:
    for rank, (doc_id, _) in enumerate(ranking[:k], start=1):
        if qrels.get(doc_id, 0) > 0:
            return 1.0 / rank
    return 0.0


def effectiveness(ndcg: float, mrr: float) -> float:
    return 0.5 * ndcg + 0.5 * mrr


def utilities(effs: Sequence[float], lats: Sequence[float], lam: float) -> list[float]:
    """Utility of every strategy for one query."""
    max_lat = max(lats)
    out = []
    for eff, lat in zip(effs, lats, strict=True):
        saved = 1.0 - (lat / max_lat) if max_lat > 0 else 0.0
        out.append((1.0 - lam) * eff + lam * saved)
    return out
