"""HTTP-level tests with FastAPI's TestClient."""

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.generator import OpenAICompatGenerator
from app.main import create_app


def _payload(demo):
    _, queries, qrels = demo
    return {"queries": [{"id": k, "text": v} for k, v in queries.items()], "qrels": qrels}


def test_health_and_empty_index_is_409(demo):
    with TestClient(create_app(Settings())) as c:
        h = c.get("/health").json()
        assert h["status"] == "ok" and h["documents"] == 0 and h["router_loaded"] is False
        r = c.post("/search", json={"query": "bm25"})
        assert r.status_code == 409


def test_add_documents_upsert_and_autoid(client):
    n = client.get("/health").json()["documents"]
    r = client.post("/documents", json={"documents": [{"text": "brand new document about quokkas"}, {"id": "bm25-1", "text": "replaced text"}]})
    body = r.json()
    assert r.status_code == 201 and body["added"] == 2 and body["ids"][1] == "bm25-1"
    assert body["total"] == n + 1  # one new, one overwritten
    hit = client.post("/search", json={"query": "quokkas", "strategy": "bm25"}).json()["hits"][0]
    assert hit["text"].startswith("brand new") and hit["doc_id"].startswith("doc-")


@pytest.mark.parametrize("strategy", ["bm25", "light", "heavy"])
def test_search_each_strategy(client, strategy):
    r = client.post("/search", json={"query": "okapi bm25 term frequency saturation parameters", "top_k": 3, "strategy": strategy})
    assert r.status_code == 200
    body = r.json()
    assert body["route"] == {"strategy": strategy, "source": "forced", "probabilities": None, "confidence": None, "escalated": False}
    assert body["hits"][0]["doc_id"] == "bm25-1"
    assert [h["rank"] for h in body["hits"]] == [1, 2, 3]
    assert body["timings_ms"]["total"] >= body["timings_ms"]["bm25"]


def test_search_validation(client):
    assert client.post("/search", json={"query": ""}).status_code == 422
    assert client.post("/search", json={"query": "x", "strategy": "nope"}).status_code == 422
    assert client.post("/search", json={"query": "x", "top_k": 0}).status_code == 422


def test_auto_without_router_uses_default(client):
    r = client.post("/search", json={"query": "reranker latency", "strategy": "auto"}).json()
    assert r["route"]["source"] == "default" and r["route"]["strategy"] == "light"


def test_router_fit_then_auto_routes_and_evaluate(client, demo):
    fit = client.post("/router/fit", json={**_payload(demo), "test_size": 0.25, "seed": 0})
    assert fit.status_code == 200, fit.text
    rep = fit.json()
    assert rep["n_train"] + rep["n_test"] == 24 and rep["n_test"] == 6
    assert sum(rep["label_distribution"].values()) == 24
    assert client.get("/health").json()["router_loaded"] is True

    routed = client.post("/search", json={"query": "choose reranker per query to save latency"}).json()
    assert routed["route"]["source"] == "router"
    assert sum(routed["route"]["probabilities"].values()) == pytest.approx(1.0, abs=1e-4)

    only = client.post("/route", json={"query": "choose reranker per query to save latency"}).json()
    assert only["strategy"] in {"bm25", "light", "heavy"} and only["source"] == "router"

    ev = client.post("/evaluate", json=_payload(demo))
    assert ev.status_code == 200
    table = ev.json()["strategies"]
    assert set(table) == {"bm25", "light", "heavy", "oracle", "adaptive"}
    assert table["oracle"]["ndcg@10"] >= max(table[s]["ndcg@10"] for s in ("bm25", "light", "heavy")) - 1e-9


def test_router_fit_save_requires_router_path(client, demo):
    r = client.post("/router/fit", json={**_payload(demo), "save": True})
    assert r.status_code == 400


def test_router_fit_without_judged_queries_is_422(client):
    r = client.post("/router/fit", json={"queries": [{"id": "z", "text": "hello"}], "qrels": {"other": {"d": 1}}})
    assert r.status_code == 422


def test_ask_extractive_default(client):
    r = client.post("/ask", json={"query": "what is okapi bm25 term frequency saturation", "strategy": "light"})
    assert r.status_code == 200
    body = r.json()
    assert body["generator"] == "extractive" and "[1]" in body["answer"]
    assert body["sources"][0]["doc_id"] == "bm25-1"


def test_ask_with_openai_compatible_generator_via_mock_transport(demo):
    corpus, _, _ = demo
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": "  BM25 saturates term frequency. [1]  "}}]})

    gen = OpenAICompatGenerator("http://llm.test/v1", "sk-test", "my-model", transport=httpx.MockTransport(handler))
    with TestClient(create_app(Settings(), generator=gen)) as c:
        c.post("/documents", json={"documents": [{"id": d["id"], "title": d["title"], "text": d["text"]} for d in corpus]})
        r = c.post("/ask", json={"query": "okapi bm25 term frequency saturation", "top_k": 2, "strategy": "bm25"})
    assert r.status_code == 200
    assert r.json()["answer"] == "BM25 saturates term frequency. [1]"
    assert r.json()["generator"] == "openai-compatible"
    assert seen["url"] == "http://llm.test/v1/chat/completions" and seen["auth"] == "Bearer sk-test"
    assert seen["body"]["model"] == "my-model"
    user_msg = seen["body"]["messages"][-1]["content"]
    assert "[1]" in user_msg and "[2]" in user_msg and "okapi bm25" in user_msg.lower()


def test_ask_llm_failure_is_502(demo):
    corpus, _, _ = demo
    gen = OpenAICompatGenerator("http://llm.test/v1", None, "m", transport=httpx.MockTransport(lambda r: httpx.Response(500, json={})))
    with TestClient(create_app(Settings(), generator=gen)) as c:
        c.post("/documents", json={"documents": [{"text": "some text about bm25"}]})
        assert c.post("/ask", json={"query": "bm25"}).status_code == 502


def test_ask_no_hits(client):
    r = client.post("/ask", json={"query": "zzzzqqqq", "strategy": "bm25"})
    assert r.status_code == 200 and "could not find" in r.json()["answer"].lower()


def test_startup_loads_corpus_and_router(tmp_path, demo):
    from pathlib import Path

    from app.router import TfidfLogRegRouter

    router = TfidfLogRegRouter()
    router.fit(["a b", "c d"], [0, 2])
    rp = tmp_path / "r.joblib"
    router.save(rp)
    root = Path(__file__).resolve().parent.parent
    settings = Settings(corpus_path=str(root / "data/demo/corpus.jsonl"), router_path=str(rp))
    with TestClient(create_app(settings)) as c:
        h = c.get("/health").json()
        assert h["documents"] == 32 and h["router_loaded"] is True
        assert h["router_type"] == "tfidf" and h["router_mode"] == "trained"


def test_delete_documents_clears_index_and_search_409(client):
    assert client.get("/health").json()["documents"] > 0
    r = client.delete("/documents")
    assert r.status_code == 204
    assert client.get("/health").json()["documents"] == 0
    assert client.post("/search", json={"query": "bm25"}).status_code == 409


def test_health_reports_fallback_when_router_path_missing(tmp_path):
    settings = Settings(router_path=str(tmp_path / "does_not_exist.joblib"), default_strategy="bm25")
    with TestClient(create_app(settings)) as c:
        h = c.get("/health").json()
        assert h["router_loaded"] is False
        assert h["router_type"] is None
        assert h["router_mode"] == "fallback"
        assert h["fallback_strategy"] == "bm25"
        r = c.post("/route", json={"query": "anything"}).json()
        assert r["source"] == "default" and r["strategy"] == "bm25"


def test_evaluate_without_judged_queries_is_422(client):
    r = client.post("/evaluate", json={"queries": [{"id": "z", "text": "hello"}], "qrels": {"other": {"d": 1}}})
    assert r.status_code == 422


def test_startup_dispatches_bert_router(tmp_path, monkeypatch):
    import json
    from app.router import BertRouter

    bert_dir = tmp_path / "bert"
    bert_dir.mkdir()
    (bert_dir / "router_meta.json").write_text(
        json.dumps({"router_type": "bert", "model_name": "bert-base-uncased", "max_length": 64}),
        encoding="utf-8",
    )

    def fake_setup(self, source):
        self._tok = object()
        self._model = object()

    monkeypatch.setattr(BertRouter, "_setup", fake_setup)
    settings = Settings(router_path=str(bert_dir))
    with TestClient(create_app(settings)) as c:
        h = c.get("/health").json()
        assert h["router_loaded"] is True and h["router_type"] == "bert" and h["router_mode"] == "trained"


def test_ui_static_and_artifacts_contract(client):
    html = client.get("/ui/")
    assert html.status_code == 200
    assert 'dir="rtl"' in html.text and 'lang="fa"' in html.text

    art = client.get("/api/ui/artifacts")
    assert art.status_code == 200
    body = art.json()
    assert body["source_badge"] in {"saved_artifact", "missing"}
    assert "runtime" in body and body["runtime"]["documents_indexed"] > 0

    trace = client.post("/api/ui/trace", json={"query": "zzzzqqqqnonexistent", "strategy": "bm25", "top_k": 3})
    assert trace.status_code == 200
    tb = trace.json()
    assert tb["source_badge"] == "live_run"
    assert tb["retrieval"]["zero_candidates"] is True
    assert tb["retrieval"]["candidate_count"] == 0
    assert tb["routing"]["strategy"] == "bm25"
    assert "rerank_ms" in tb["reranking"] and tb["generation"]["enabled"] is True


def test_ui_labels_and_guarded_rerun(tmp_path):
    import json
    from fastapi import FastAPI
    from app.generator import ExtractiveGenerator
    from app.pipeline import AdaptivePipeline, RagIndex
    from app.rerankers import build_rerankers
    from app.ui_api import build_ui_router

    res_dir = tmp_path / "results"
    full = res_dir / "nfcorpus_full"
    full.mkdir(parents=True)
    (full / "provenance.json").write_text(
        json.dumps({"splits": {"test": {"zero_candidate_ids": ["PLAIN-1098"]}}}),
        encoding="utf-8",
    )
    (full / "labels_test.csv").write_text(
        "qid,query,class,best_model,best_utility,bm25_ndcg,bm25_mrr,bm25_effectiveness,bm25_latency,bm25_utility,"
        "light_ndcg,light_mrr,light_effectiveness,light_latency,light_utility,"
        "heavy_ndcg,heavy_mrr,heavy_effectiveness,heavy_latency,heavy_utility\n"
        "PLAIN-1098,eggnog,0,bm25,0.0,0,0,0,0.001,0,0,0,0,0.001,0,0,0,0,0.001,0\n"
        "PLAIN-1018,DHA,2,heavy,0.74,0.49,0.33,0.41,0.0001,0.44,0.51,0.33,0.42,0.03,0.45,0.57,1.0,0.78,0.37,0.74\n",
        encoding="utf-8",
    )
    settings = Settings()
    pipe = AdaptivePipeline(RagIndex(), build_rerankers(settings), settings)
    app = FastAPI()
    app.include_router(build_ui_router(pipe, ExtractiveGenerator(), settings, results_dir=res_dir))
    with TestClient(app) as c:
        lbl = c.get("/api/ui/labels?split=test&filter=zero_cand").json()
        assert lbl["source_badge"] == "saved_artifact"
        assert lbl["total"] == 1 and lbl["rows"][0]["qid"] == "PLAIN-1098"
        assert lbl["rows"][0]["zero_candidates"] is True

        denied = c.post("/api/ui/rerun", json={"confirm": False, "split": "test"})
        assert denied.status_code == 400

        ok = c.post("/api/ui/rerun", json={"confirm": True, "split": "test", "lambda_cost": 0.05, "label": "unit"})
        assert ok.status_code == 200
        rec = ok.json()
        assert rec["source_badge"] == "live_run" and rec["n_queries"] == 2
        assert (res_dir / "ui_runs").is_dir()
        assert len(list((res_dir / "ui_runs").glob("run_*.json"))) == 1
        assert not (res_dir / "nfcorpus_eval.json").exists()
