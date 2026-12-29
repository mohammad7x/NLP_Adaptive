"""Labeling, router training and evaluation (the paper's experimental loop).

Steps:
  1. ``collect_runs``  - run BM25 / light / heavy on every query, recording rankings + latency.
  2. ``label_runs``    - utility per strategy; label = argmax utility (ties -> cheaper strategy).
  3. split + ``router.fit`` on the train part.
  4. ``evaluate``      - fixed pipelines vs. oracle vs. adaptive router on the held-out part.
"""

from __future__ import annotations

import random
import statistics
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .metrics import Ranking, effectiveness, mrr_at_k, ndcg_at_k, utilities
from .pipeline import AdaptivePipeline
from .router import N_CLASSES, STRATEGIES, QueryRouter, choose


@dataclass
class QueryRuns:
    qid: str
    query: str
    rankings: list[list[tuple[str, float]]]  # per class
    latencies: list[float]  # seconds, per class


@dataclass
class QueryLabel:
    qid: str
    query: str
    ndcg: list[float]
    mrr: list[float]
    eff: list[float]
    latency: list[float]
    utility: list[float]
    label: int  # 0 bm25, 1 light, 2 heavy

    @property
    def best_model(self) -> str:
        return STRATEGIES[self.label]


def collect_runs(
    pipeline: AdaptivePipeline, queries: Mapping[str, str], qrels: Mapping[str, Mapping[str, int]], k: int = 10
) -> list[QueryRuns]:
    """Run all pipelines for every query that has judgments (others are skipped)."""
    out = []
    judged = [(qid, text) for qid, text in queries.items() if qid in qrels]
    if judged:
        pipeline.run_all(judged[0][1], k=k)  # warm-up (imports, lazy model loading) so it is not timed
    for qid, text in judged:
        rankings, lats = pipeline.run_all(text, k=k)
        out.append(QueryRuns(qid, text, rankings, lats))
    return out


def label_runs(runs: Sequence[QueryRuns], qrels: Mapping[str, Mapping[str, int]], lam: float, k: int = 10) -> list[QueryLabel]:
    labels = []
    for r in runs:
        judged = dict(qrels[r.qid])
        ndcgs = [ndcg_at_k(rk, judged, k) for rk in r.rankings]
        mrrs = [mrr_at_k(rk, judged, k) for rk in r.rankings]
        effs = [effectiveness(n, m) for n, m in zip(ndcgs, mrrs)]
        utils = utilities(effs, r.latencies, lam)
        best = max(range(N_CLASSES), key=lambda c: (utils[c], -c))  # tie -> cheaper class
        labels.append(QueryLabel(r.qid, r.query, ndcgs, mrrs, effs, list(r.latencies), utils, best))
    return labels


def split_ids(ids: Sequence[str], test_size: float, seed: int = 0) -> tuple[list[str], list[str]]:
    ids = list(ids)
    random.Random(seed).shuffle(ids)
    n_test = int(round(len(ids) * test_size))
    return ids[n_test:], ids[:n_test]  # (train, test)


def _summary(ndcgs: list[float], mrrs: list[float], lats: list[float]) -> dict:
    return {
        "ndcg@10": round(statistics.fmean(ndcgs), 4),
        "mrr@10": round(statistics.fmean(mrrs), 4),
        "mean_latency_ms": round(statistics.fmean(lats) * 1000, 3),
        "median_latency_ms": round(statistics.median(lats) * 1000, 3),
    }


def evaluate(
    labels: Sequence[QueryLabel], router: QueryRouter | None, min_confidence: float = 0.0
) -> dict:
    """Compare fixed pipelines, the oracle and (if a router is given) the adaptive router."""
    if not labels:
        raise ValueError("nothing to evaluate")
    table: dict[str, dict] = {}
    for c, name in enumerate(STRATEGIES):
        table[name] = _summary([l.ndcg[c] for l in labels], [l.mrr[c] for l in labels], [l.latency[c] for l in labels])
    table["oracle"] = _summary(
        [l.ndcg[l.label] for l in labels], [l.mrr[l.label] for l in labels], [l.latency[l.label] for l in labels]
    )
    report: dict = {"n_queries": len(labels), "strategies": table}
    report["oracle_distribution"] = {STRATEGIES[c]: sum(l.label == c for l in labels) for c in range(N_CLASSES)}

    if router is not None:
        chosen, overheads = [], []
        for l in labels:
            t0 = time.perf_counter()
            probs = router.predict_proba(l.query)
            overheads.append(time.perf_counter() - t0)
            chosen.append(choose(probs, min_confidence)[0])
        table["adaptive"] = _summary(
            [l.ndcg[c] for l, c in zip(labels, chosen)],
            [l.mrr[c] for l, c in zip(labels, chosen)],
            [l.latency[c] + o for l, c, o in zip(labels, chosen, overheads)],  # router overhead included
        )
        report["adaptive_distribution"] = {STRATEGIES[c]: chosen.count(c) for c in range(N_CLASSES)}
        report["router_accuracy_vs_oracle"] = round(sum(c == l.label for l, c in zip(labels, chosen)) / len(labels), 4)
        report["router_mean_overhead_ms"] = round(statistics.fmean(overheads) * 1000, 3)
    return report


def labels_to_rows(labels: Sequence[QueryLabel]) -> list[dict]:
    """Flat rows (one per query) in the same spirit as the public labeling repo's CSV."""
    rows = []
    for l in labels:
        row = {"qid": l.qid, "query": l.query, "class": l.label, "best_model": l.best_model, "best_utility": l.utility[l.label]}
        for c, name in enumerate(STRATEGIES):
            row[f"{name}_ndcg"] = l.ndcg[c]
            row[f"{name}_mrr"] = l.mrr[c]
            row[f"{name}_effectiveness"] = l.eff[c]
            row[f"{name}_latency"] = l.latency[c]
            row[f"{name}_utility"] = l.utility[c]
        rows.append(row)
    return rows


def fit_router(
    router: QueryRouter,
    labels: Sequence[QueryLabel],
    test_size: float = 0.25,
    seed: int = 0,
    min_confidence: float = 0.0,
) -> dict:
    """Split labelled queries, fit on the train part, evaluate on the held-out part."""
    by_id = {l.qid: l for l in labels}
    if len(labels) < 8:  # too few to hold anything out
        test_size = 0.0
    train_ids, test_ids = split_ids(list(by_id), test_size, seed)
    train = [by_id[i] for i in train_ids]
    fit_info = router.fit([l.query for l in train], [l.label for l in train])
    report = {"n_train": len(train), "n_test": len(test_ids), "test_query_ids": test_ids, "fit": fit_info}
    if test_ids:
        report["test_evaluation"] = evaluate([by_id[i] for i in test_ids], router, min_confidence)
    return report
