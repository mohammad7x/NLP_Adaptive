"""Unit tests for metrics, BM25, labeling and routers (no HTTP)."""

import math

import pytest

from app.bm25 import BM25Index
from app.experiments import QueryRuns, evaluate, fit_router, label_runs, split_ids
from app.metrics import effectiveness, mrr_at_k, ndcg_at_k, utilities
from app.router import TfidfLogRegRouter, choose, downsample_to_minority


# ---------------------------------------------------------------- metrics
def test_ndcg_perfect_and_swapped():
    qrels = {"a": 2, "b": 1}
    assert ndcg_at_k([("a", 1), ("b", 0.5)], qrels) == pytest.approx(1.0)
    swapped = ndcg_at_k([("b", 1), ("a", 0.5)], qrels)
    # DCG = 1/log2(2) + 3/log2(3);  IDCG = 3/log2(2) + 1/log2(3)
    expected = (1 / 1 + 3 / math.log2(3)) / (3 / 1 + 1 / math.log2(3))
    assert swapped == pytest.approx(expected)
    assert swapped < 1.0


def test_ndcg_mrr_edge_cases():
    assert ndcg_at_k([("x", 1)], {}) == 0.0
    assert mrr_at_k([("x", 1), ("y", 1), ("a", 1)], {"a": 1}) == pytest.approx(1 / 3)
    assert mrr_at_k([("x", 1)], {"a": 1}) == 0.0
    assert mrr_at_k([("x", 1)] * 3 + [("a", 1)], {"a": 1}, k=3) == 0.0  # outside the cut-off


def test_utility_matches_paper_formula():
    effs, lats, lam = [0.5, 0.8, 0.9], [0.01, 0.05, 0.20], 0.05
    u = utilities(effs, lats, lam)
    assert u[0] == pytest.approx(0.95 * 0.5 + 0.05 * (1 - 0.01 / 0.20))
    assert u[1] == pytest.approx(0.95 * 0.8 + 0.05 * (1 - 0.05 / 0.20))
    assert u[2] == pytest.approx(0.95 * 0.9 + 0.05 * 0.0)  # slowest strategy gets no latency credit


def test_utility_zero_latency_does_not_divide_by_zero():
    assert utilities([1.0, 1.0], [0.0, 0.0], 0.05) == pytest.approx([0.95, 0.95])


# ---------------------------------------------------------------- BM25
def test_bm25_ranks_matching_doc_first_and_stems():
    idx = BM25Index()
    idx.build(["cats chase mice in the garden", "dogs bark at the moon", "stock markets fell sharply"])
    hits = idx.search("cat chasing mouse", top_k=3)
    assert hits[0][0] == 0
    assert all(score > 0 for _, score in hits)
    assert idx.search("zzzz unknownword", top_k=3) == []


def test_bm25_length_normalisation_prefers_shorter_doc_for_equal_tf():
    idx = BM25Index()
    idx.build(["apple", "apple " + "filler " * 50, "banana"])
    ids = [i for i, _ in idx.search("apple", 2)]
    assert ids == [0, 1]


def test_cross_encoder_fp16_is_opt_in(monkeypatch):
    import sys
    from types import SimpleNamespace
    from app.rerankers import CrossEncoderReranker

    class FakeEncoder:
        def __init__(self, *args, **kwargs):
            self.converted = False
            self.model = self

        def half(self):
            self.converted = True

        def predict(self, pairs, **kwargs):
            return [0.5] * len(pairs)

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(CrossEncoder=FakeEncoder))
    default = CrossEncoderReranker("example")
    fp16 = CrossEncoderReranker("example", fp16=True)
    assert default.score("query", ["document"]) == [0.5]
    assert fp16.score("query", ["document"]) == [0.5]
    assert not default._model.converted
    assert fp16._model.converted


# ---------------------------------------------------------------- labeling
def _runs(rankings, latencies, qid="q1"):
    return QueryRuns(qid, "text", rankings, latencies)


def test_label_prefers_cheapest_when_effectiveness_ties():
    good = [("a", 1.0)]
    runs = [_runs([good, good, good], [0.001, 0.01, 0.1])]
    (lab,) = label_runs(runs, {"q1": {"a": 1}}, lam=0.05)
    assert lab.label == 0


def test_label_picks_heavy_when_it_is_much_better():
    bad, good = [("x", 1.0)], [("a", 1.0)]
    runs = [_runs([bad, bad, good], [0.001, 0.01, 0.1])]
    (lab,) = label_runs(runs, {"q1": {"a": 1}}, lam=0.05)
    assert lab.label == 2 and lab.best_model == "heavy"


def test_label_picks_light_when_heavy_adds_nothing():
    bad, good = [("x", 1.0)], [("a", 1.0)]
    runs = [_runs([bad, good, good], [0.001, 0.01, 0.1])]
    (lab,) = label_runs(runs, {"q1": {"a": 1}}, lam=0.05)
    assert lab.label == 1


def test_large_lambda_pushes_towards_light_models():
    bad, good = [("x", 1.0)], [("a", 1.0)]
    runs = [_runs([bad, bad, good], [0.001, 0.01, 0.1])]
    (lab,) = label_runs(runs, {"q1": {"a": 1}}, lam=0.9)
    assert lab.label == 0


# ---------------------------------------------------------------- router
def _synthetic_queries(n=40):
    qs, ys = [], []
    for i in range(n):
        qs.append(f"cheap lookup term{i}")
        ys.append(0)
        qs.append(f"explain why complicated reasoning case{i}")
        ys.append(2)
    return qs, ys


def test_router_learns_separable_classes_and_probs_sum_to_one():
    qs, ys = _synthetic_queries()
    router = TfidfLogRegRouter()
    info = router.fit(qs, ys)
    assert info["train_accuracy"] > 0.95
    p = router.predict_proba("cheap lookup termX")
    assert len(p) == 3 and sum(p) == pytest.approx(1.0)
    assert p[0] > p[2] and p[1] == 0.0  # class 1 never seen -> probability 0
    assert router.predict_proba("explain why complicated reasoning caseX")[2] > 0.5


def test_router_single_class_and_save_load(tmp_path):
    router = TfidfLogRegRouter()
    router.fit(["a b", "c d", "e f"], [1, 1, 1])
    assert router.predict_proba("anything") == [0.0, 1.0, 0.0]

    qs, ys = _synthetic_queries(10)
    r2 = TfidfLogRegRouter()
    r2.fit(qs, ys)
    path = tmp_path / "router.joblib"
    r2.save(path)
    r3 = TfidfLogRegRouter.load(path)
    assert r3.predict_proba("cheap lookup term3") == pytest.approx(r2.predict_proba("cheap lookup term3"))


def test_downsample_balances_to_minority_and_skips_tiny_classes():
    qs = [f"q{i}" for i in range(30)]
    ys = [0] * 20 + [1] * 10
    dq, dy = downsample_to_minority(qs, ys)
    assert dy.count(0) == dy.count(1) == 10
    qs2, ys2 = downsample_to_minority(qs[:23], [0] * 20 + [2] * 3)  # minority too small -> untouched
    assert len(qs2) == 23


def test_confidence_escalation():
    assert choose([0.4, 0.35, 0.25], min_confidence=0.0) == (0, False)
    assert choose([0.4, 0.35, 0.25], min_confidence=0.5) == (2, True)
    assert choose([0.9, 0.05, 0.05], min_confidence=0.5) == (0, False)
    assert choose([0.1, 0.1, 0.8], min_confidence=0.95) == (2, False)  # already heavy: nothing to escalate


# ---------------------------------------------------------------- experiment loop
def _label_set(n=40):
    """Queries named 'easy*' -> bm25 is best, 'hard*' -> heavy is best (by construction)."""
    runs, qrels = [], {}
    for i in range(n):
        kind = "easy" if i % 2 == 0 else "hard"
        qid = f"{kind}{i}"
        good, bad = [("a", 1.0)], [("x", 1.0)]
        rankings = [good, good, good] if kind == "easy" else [bad, bad, good]
        runs.append(QueryRuns(qid, f"{kind} question number {i}", rankings, [0.001, 0.01, 0.1]))
        qrels[qid] = {"a": 1}
    return label_runs(runs, qrels, lam=0.05)


def test_fit_router_and_evaluate_end_to_end():
    labels = _label_set()
    assert {l.label for l in labels} == {0, 2}
    router = TfidfLogRegRouter()
    report = fit_router(router, labels, test_size=0.25, seed=1)
    assert report["n_train"] + report["n_test"] == 40 and report["n_test"] == 10
    ev = report["test_evaluation"]
    assert ev["router_accuracy_vs_oracle"] == 1.0
    s = ev["strategies"]
    # adaptive matches the oracle's quality but is cheaper than always running the heavy reranker
    assert s["adaptive"]["ndcg@10"] == pytest.approx(s["heavy"]["ndcg@10"])
    assert s["adaptive"]["mean_latency_ms"] < s["heavy"]["mean_latency_ms"]
    assert s["bm25"]["ndcg@10"] < s["heavy"]["ndcg@10"]


def test_evaluate_without_router_has_no_adaptive_row():
    rep = evaluate(_label_set(10), router=None)
    assert "adaptive" not in rep["strategies"] and "oracle" in rep["strategies"]


def test_split_is_deterministic_and_disjoint():
    ids = [f"q{i}" for i in range(20)]
    a = split_ids(ids, 0.25, seed=3)
    assert a == split_ids(ids, 0.25, seed=3)
    assert not set(a[0]) & set(a[1]) and len(a[1]) == 5


def test_load_router_type_dispatch(tmp_path, monkeypatch):
    import json
    import joblib
    from app.router import BertRouter, load_router

    qs, ys = _synthetic_queries(6)
    r = TfidfLogRegRouter(C=2.0, seed=7)
    r.fit(qs, ys)
    tfidf_path = tmp_path / "tfidf.joblib"
    r.save(tfidf_path)
    loaded = load_router(tfidf_path)
    assert isinstance(loaded, TfidfLogRegRouter)
    assert loaded.C == 2.0 and loaded.predict_proba("cheap lookup term1") == pytest.approx(r.predict_proba("cheap lookup term1"))

    # Legacy artifact without router_type tag should still load as TF-IDF.
    legacy = joblib.load(tfidf_path)
    legacy.pop("router_type", None)
    legacy_path = tmp_path / "legacy.joblib"
    joblib.dump(legacy, legacy_path)
    assert isinstance(load_router(legacy_path), TfidfLogRegRouter)

    # Unknown type and missing path fail loudly.
    bad_path = tmp_path / "bad.joblib"
    joblib.dump({"router_type": "unknown"}, bad_path)
    with pytest.raises(ValueError, match="Unknown file router_type"):
        load_router(bad_path)
    with pytest.raises(FileNotFoundError):
        load_router(tmp_path / "missing.joblib")

    # Directory with router_meta.json dispatches to BertRouter.load.
    bert_dir = tmp_path / "bert_router"
    bert_dir.mkdir()
    (bert_dir / "router_meta.json").write_text(
        json.dumps({"router_type": "bert", "model_name": "bert-base-uncased", "max_length": 48}),
        encoding="utf-8",
    )
    called = {}

    def fake_setup(self, source):
        called["source"] = source
        called["max_length"] = self.max_length
        self._tok = object()
        self._model = object()

    monkeypatch.setattr(BertRouter, "_setup", fake_setup)
    b = load_router(bert_dir, device="cpu")
    assert isinstance(b, BertRouter) and b.is_fitted
    assert called == {"source": str(bert_dir), "max_length": 48}

    # Unknown directory router_type raises ValueError.
    bad_dir = tmp_path / "bad_dir"
    bad_dir.mkdir()
    (bad_dir / "router_meta.json").write_text(json.dumps({"router_type": "other"}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown directory router_type"):
        load_router(bad_dir)
