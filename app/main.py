"""FastAPI application. Run with:  uvicorn app.main:app --reload"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .config import Settings, load_settings
from .datasets import load_corpus
from .experiments import collect_runs, evaluate, fit_router, label_runs
from .generator import Generator, build_generator
from .pipeline import AdaptivePipeline, EmptyIndexError, RagIndex, SearchOutcome
from .rerankers import build_rerankers
from .router import N_CLASSES, STRATEGIES, TfidfLogRegRouter, load_router
from .schemas import (
    AskIn, AskOut, DocumentsIn, DocumentsOut, EvaluateIn, HitOut, RouteIn, RouteOut,
    RouterFitIn, SearchIn, SearchOut,
)
from .ui_api import DEFAULT_UI_DIR, build_ui_router

log = logging.getLogger("adaptive-rag")


def _hits(outcome: SearchOutcome) -> list[HitOut]:
    return [HitOut(rank=h.rank, doc_id=h.doc_id, title=h.title, text=h.text, score=h.score, bm25_score=h.bm25_score) for h in outcome.hits]


def _route(outcome: SearchOutcome) -> RouteOut:
    r = outcome.route
    return RouteOut(strategy=r.strategy, source=r.source, probabilities=r.probabilities, confidence=r.confidence, escalated=r.escalated)


def create_app(
    settings: Settings | None = None,
    pipeline: AdaptivePipeline | None = None,
    generator: Generator | None = None,
) -> FastAPI:
    settings = settings or load_settings()
    index = RagIndex()
    pipeline = pipeline or AdaptivePipeline(index, build_rerankers(settings), settings)
    index = pipeline.index
    generator = generator or build_generator(settings)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if settings.corpus_path:
            for d in load_corpus(settings.corpus_path):
                index.add(d["text"], d["title"], d["id"])
            log.info("loaded %d documents from %s", len(index), settings.corpus_path)
        if settings.router_path:
            if Path(settings.router_path).exists():
                pipeline.router = load_router(settings.router_path, device=settings.device)
                log.info("loaded %s router from %s", getattr(pipeline.router, "router_type", "unknown"), settings.router_path)
            else:
                log.warning(
                    "ROUTER_PATH %s not found; falling back to default strategy %r",
                    settings.router_path,
                    settings.default_strategy,
                )
        yield

    app = FastAPI(
        title="Adaptive Re-Ranking RAG API",
        version=__version__,
        description="Per-query routing between BM25, a light reranker and a heavy reranker "
        "(after 'Adaptive Re-Ranking', arXiv:2606.25249), plus answer generation.",
        lifespan=lifespan,
    )

    @app.exception_handler(EmptyIndexError)
    async def _empty_index(_: Request, exc: EmptyIndexError):
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.get("/health")
    def health():
        loaded = pipeline.router is not None
        return {
            "status": "ok",
            "documents": len(index),
            "reranker_backend": settings.reranker_backend,
            "router_loaded": loaded,
            "router_type": getattr(pipeline.router, "router_type", type(pipeline.router).__name__) if loaded else None,
            "router_mode": "trained" if loaded else "fallback",
            "fallback_strategy": settings.default_strategy,
            "generator": generator.name,
        }

    # ---- documents ----------------------------------------------------------------
    @app.post("/documents", response_model=DocumentsOut, status_code=201)
    def add_documents(body: DocumentsIn):
        if body.replace:
            index.clear()
        ids = [index.add(d.text, d.title, d.id) for d in body.documents]
        return DocumentsOut(added=len(ids), total=len(index), ids=ids)

    @app.delete("/documents", status_code=204)
    def clear_documents():
        index.clear()

    # ---- retrieval ----------------------------------------------------------------
    @app.post("/route")
    def route_only(body: RouteIn):
        """Which pipeline would the router pick for this query? (no retrieval)"""
        info = pipeline.route(body.query, "auto")
        return {"query": body.query, **_route_dict(info)}

    def _route_dict(info) -> dict:
        return RouteOut(
            strategy=info.strategy, source=info.source, probabilities=info.probabilities,
            confidence=info.confidence, escalated=info.escalated,
        ).model_dump()

    @app.post("/search", response_model=SearchOut)
    def search(body: SearchIn):
        outcome = pipeline.search(body.query, body.top_k, body.strategy)
        return SearchOut(query=body.query, route=_route(outcome), hits=_hits(outcome), timings_ms=outcome.timings_ms)

    @app.post("/ask", response_model=AskOut)
    def ask(body: AskIn):
        outcome = pipeline.search(body.query, body.top_k, body.strategy)
        passages = [f"{h.title}. {h.text}" if h.title else h.text for h in outcome.hits]
        if not passages:
            answer = "I could not find any relevant documents."
        else:
            try:
                answer = generator.generate(body.query, passages)
            except httpx.HTTPError as exc:
                raise HTTPException(status_code=502, detail=f"LLM backend error: {exc}") from exc
        return AskOut(
            query=body.query, answer=answer, generator=generator.name, route=_route(outcome),
            sources=_hits(outcome), timings_ms=outcome.timings_ms,
        )

    # ---- router training / evaluation ----------------------------------------------
    @app.post("/router/fit")
    def router_fit(body: RouterFitIn):
        """Label the given queries with the utility rule, train the router on a train split
        and report held-out results. The trained router is used by strategy="auto"."""
        queries = {q.id: q.text for q in body.queries}
        lam = settings.lambda_cost if body.lambda_cost is None else body.lambda_cost
        runs = collect_runs(pipeline, queries, body.qrels)
        if not runs:
            raise HTTPException(status_code=422, detail="None of the queries has judgments in qrels.")
        labels = label_runs(runs, body.qrels, lam)
        router = TfidfLogRegRouter(balance=body.balance, seed=body.seed)
        report = fit_router(router, labels, body.test_size, body.seed, settings.min_confidence)
        pipeline.router = router
        report["label_distribution"] = {STRATEGIES[c]: sum(l.label == c for l in labels) for c in range(N_CLASSES)}
        report["lambda_cost"] = lam
        report["saved_to"] = None
        if body.save:
            if not settings.router_path:
                raise HTTPException(status_code=400, detail="Set ROUTER_PATH to enable save=true.")
            router.save(settings.router_path)
            report["saved_to"] = settings.router_path
        return report

    @app.post("/evaluate")
    def run_evaluation(body: EvaluateIn):
        """Fixed pipelines vs. oracle vs. the current router on the given queries.
        Pass held-out queries (e.g. `test_query_ids` from /router/fit)."""
        queries = {q.id: q.text for q in body.queries}
        lam = settings.lambda_cost if body.lambda_cost is None else body.lambda_cost
        runs = collect_runs(pipeline, queries, body.qrels)
        if not runs:
            raise HTTPException(status_code=422, detail="None of the queries has judgments in qrels.")
        return evaluate(label_runs(runs, body.qrels, lam), pipeline.router, settings.min_confidence)

    app.include_router(build_ui_router(pipeline, generator, settings))
    if DEFAULT_UI_DIR.is_dir():
        app.mount("/ui", StaticFiles(directory=str(DEFAULT_UI_DIR), html=True), name="ui")

    @app.get("/", include_in_schema=False)
    def root_redirect():
        return RedirectResponse(url="/ui/")

    app.state.pipeline = pipeline
    return app


app = create_app()
