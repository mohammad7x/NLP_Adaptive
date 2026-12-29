"""Saved-first UI API endpoints and guarded re-run support for the Persian RTL dashboard."""

from __future__ import annotations

import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import httpx
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from .config import Settings
from .experiments import QueryLabel, evaluate
from .generator import Generator
from .metrics import utilities
from .pipeline import AdaptivePipeline
from .router import N_CLASSES, STRATEGIES

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_DIR = ROOT_DIR / "results"
DEFAULT_UI_DIR = ROOT_DIR / "ui"


class TraceIn(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(5, ge=1, le=20)
    strategy: Literal["auto", "bm25", "light", "heavy"] = "auto"
    include_answer: bool = True


class RerunIn(BaseModel):
    confirm: bool = Field(False, description="Must be true to execute a new evaluation run.")
    split: Literal["test", "dev", "train"] = "test"
    limit: int | None = Field(None, ge=5, le=2590)
    lambda_cost: float = Field(0.05, ge=0.0, le=1.0)
    min_confidence: float = Field(0.0, ge=0.0, le=1.0)
    label: str = Field("", max_length=64)


def _read_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _zero_candidate_set(provenance: dict | None, split: str) -> set[str]:
    if not provenance:
        return set()
    return set(provenance.get("splits", {}).get(split, {}).get("zero_candidate_ids", []))


def _load_label_rows(results_dir: Path, split: str) -> list[dict]:
    csv_path = results_dir / "nfcorpus_full" / f"labels_{split}.csv"
    if not csv_path.is_file():
        return []
    with csv_path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _rows_to_query_labels(rows: list[dict], lam: float) -> list[QueryLabel]:
    out: list[QueryLabel] = []
    for row in rows:
        effs = [float(row[f"{s}_effectiveness"]) for s in STRATEGIES]
        lats = [float(row[f"{s}_latency"]) for s in STRATEGIES]
        utils = utilities(effs, lats, lam)
        best = max(range(N_CLASSES), key=lambda c: (utils[c], -c))
        out.append(
            QueryLabel(
                qid=row["qid"],
                query=row["query"],
                ndcg=[float(row[f"{s}_ndcg"]) for s in STRATEGIES],
                mrr=[float(row[f"{s}_mrr"]) for s in STRATEGIES],
                eff=effs,
                latency=lats,
                utility=utils,
                label=best,
            )
        )
    return out


def _find_saved_match(results_dir: Path, provenance: dict | None, query: str) -> dict | None:
    q_norm = query.strip().lower()
    for split in ("test", "dev", "train"):
        zeros = _zero_candidate_set(provenance, split)
        for row in _load_label_rows(results_dir, split):
            if row["qid"].lower() == q_norm or row["query"].strip().lower() == q_norm:
                return {
                    "split": split,
                    "qid": row["qid"],
                    "query": row["query"],
                    "best_model": row["best_model"],
                    "class": int(row["class"]),
                    "best_utility": float(row["best_utility"]),
                    "zero_candidates": row["qid"] in zeros,
                    "metrics": {
                        s: {
                            "ndcg@10": float(row[f"{s}_ndcg"]),
                            "mrr@10": float(row[f"{s}_mrr"]),
                            "effectiveness": float(row[f"{s}_effectiveness"]),
                            "latency_ms": round(float(row[f"{s}_latency"]) * 1000, 3),
                            "utility": float(row[f"{s}_utility"]),
                        }
                        for s in STRATEGIES
                    },
                }
    return None


def build_ui_router(
    pipeline: AdaptivePipeline,
    generator: Generator,
    settings: Settings,
    results_dir: Path | None = None,
) -> APIRouter:
    res_dir = results_dir or DEFAULT_RESULTS_DIR
    api = APIRouter(prefix="/api/ui", tags=["ui"])

    @api.get("/artifacts")
    def get_artifacts():
        eval_data = _read_json(res_dir / "nfcorpus_eval.json")
        provenance = _read_json(res_dir / "nfcorpus_full" / "provenance.json")
        ui_runs_dir = res_dir / "ui_runs"
        saved_runs = []
        if ui_runs_dir.is_dir():
            for p in sorted(ui_runs_dir.glob("run_*.json"), reverse=True)[:20]:
                meta = _read_json(p) or {}
                saved_runs.append(
                    {
                        "file": p.name,
                        "timestamp_utc": meta.get("timestamp_utc"),
                        "split": meta.get("split"),
                        "n_queries": meta.get("n_queries"),
                        "lambda_cost": meta.get("lambda_cost"),
                        "label": meta.get("label", ""),
                        "evaluation": meta.get("evaluation"),
                    }
                )
        return {
            "source_badge": "saved_artifact" if eval_data else "missing",
            "has_eval": eval_data is not None,
            "has_provenance": provenance is not None,
            "eval": eval_data,
            "provenance": provenance,
            "ui_runs": saved_runs,
            "runtime": {
                "reranker_backend": settings.reranker_backend,
                "light_model": settings.light_model,
                "heavy_model": settings.heavy_model,
                "fp16": settings.reranker_fp16,
                "batch_size": settings.reranker_batch_size,
                "max_length": settings.reranker_max_length,
                "top_k_retrieve": settings.top_k_retrieve,
                "lambda_cost": settings.lambda_cost,
                "min_confidence": settings.min_confidence,
                "router_loaded": pipeline.router is not None,
                "router_type": getattr(pipeline.router, "router_type", None) if pipeline.router is not None else None,
                "router_mode": "trained" if pipeline.router is not None else "fallback",
                "fallback_strategy": settings.default_strategy,
                "documents_indexed": len(pipeline.index),
                "generator": generator.name,
            },
        }

    @api.get("/labels")
    def list_labels(
        split: Literal["train", "dev", "test"] = "test",
        limit: int = Query(50, ge=1, le=500),
        offset: int = Query(0, ge=0),
        filter_by: Literal["all", "zero_cand", "bm25", "light", "heavy"] = Query("all", alias="filter"),
        q: str = Query(""),
    ):
        provenance = _read_json(res_dir / "nfcorpus_full" / "provenance.json")
        zeros = _zero_candidate_set(provenance, split)
        rows = _load_label_rows(res_dir, split)
        if not rows:
            raise HTTPException(status_code=404, detail=f"Saved labels for split '{split}' not found.")
        q_norm = q.strip().lower()
        filtered = []
        for row in rows:
            is_zero = row["qid"] in zeros
            if filter_by == "zero_cand" and not is_zero:
                continue
            if filter_by in STRATEGIES and row["best_model"] != filter_by:
                continue
            if q_norm and q_norm not in row["qid"].lower() and q_norm not in row["query"].lower():
                continue
            filtered.append(
                {
                    "qid": row["qid"],
                    "query": row["query"],
                    "class": int(row["class"]),
                    "best_model": row["best_model"],
                    "best_utility": round(float(row["best_utility"]), 4),
                    "zero_candidates": is_zero,
                    "bm25_ndcg": round(float(row["bm25_ndcg"]), 4),
                    "light_ndcg": round(float(row["light_ndcg"]), 4),
                    "heavy_ndcg": round(float(row["heavy_ndcg"]), 4),
                    "bm25_latency_ms": round(float(row["bm25_latency"]) * 1000, 3),
                    "light_latency_ms": round(float(row["light_latency"]) * 1000, 3),
                    "heavy_latency_ms": round(float(row["heavy_latency"]) * 1000, 3),
                }
            )
        return {
            "source_badge": "saved_artifact",
            "split": split,
            "total": len(filtered),
            "offset": offset,
            "limit": limit,
            "rows": filtered[offset : offset + limit],
        }

    @api.post("/trace")
    def trace_query(body: TraceIn):
        provenance = _read_json(res_dir / "nfcorpus_full" / "provenance.json")
        saved_match = _find_saved_match(res_dir, provenance, body.query)
        outcome = pipeline.search(body.query, body.top_k, body.strategy)

        gen_ms = 0.0
        answer = None
        if body.include_answer:
            t_gen = time.perf_counter()
            passages = [f"{h.title}. {h.text}" if h.title else h.text for h in outcome.hits]
            if not passages:
                answer = "سند مرتبطی در شاخص بازیابی یافت نشد (صفر کاندیدا)."
            else:
                try:
                    answer = generator.generate(body.query, passages)
                except httpx.HTTPError as exc:
                    raise HTTPException(status_code=502, detail=f"LLM backend error: {exc}") from exc
            gen_ms = (time.perf_counter() - t_gen) * 1000

        chosen_reranker = None
        if outcome.route.strategy in {"light", "heavy"}:
            rr = pipeline.rerankers.get(outcome.route.strategy)
            chosen_reranker = getattr(rr, "name", outcome.route.strategy)

        return {
            "source_badge": "live_run",
            "query": body.query,
            "query_id": saved_match["qid"] if saved_match else None,
            "retrieval": {
                "candidate_count": outcome.candidate_count,
                "top_k_retrieve": settings.top_k_retrieve,
                "zero_candidates": outcome.candidate_count == 0,
                "bm25_top_score": round(outcome.bm25_top_score, 4) if outcome.bm25_top_score is not None else None,
                "bm25_ms": round(outcome.timings_ms["bm25"], 3),
            },
            "routing": {
                "strategy": outcome.route.strategy,
                "source": outcome.route.source,
                "router_type": getattr(pipeline.router, "router_type", None) if pipeline.router is not None else None,
                "probabilities": outcome.route.probabilities,
                "confidence": outcome.route.confidence,
                "escalated": outcome.route.escalated,
                "min_confidence": settings.min_confidence,
                "route_ms": round(outcome.timings_ms["route"], 3),
            },
            "reranking": {
                "backend": settings.reranker_backend,
                "model": chosen_reranker or "none (BM25 only)",
                "fp16": settings.reranker_fp16,
                "batch_size": settings.reranker_batch_size,
                "max_length": settings.reranker_max_length,
                "truncation_note": "pairs over 512 tokens are truncated (88/614 = 14.3% in 20-query diagnostic)"
                if settings.reranker_backend == "cross-encoder"
                else "lexical stand-in (no token truncation)",
                "rerank_ms": round(outcome.timings_ms["rerank"], 3),
            },
            "generation": {
                "enabled": body.include_answer,
                "generator": generator.name if body.include_answer else None,
                "answer": answer,
                "gen_ms": round(gen_ms, 3),
            },
            "total_ms": round(outcome.timings_ms["total"] + gen_ms, 3),
            "hits": [
                {
                    "rank": h.rank,
                    "doc_id": h.doc_id,
                    "title": h.title,
                    "text": h.text,
                    "score": round(h.score, 5),
                    "bm25_score": round(h.bm25_score, 5),
                }
                for h in outcome.hits
            ],
            "saved_match": saved_match,
        }

    @api.post("/rerun")
    def rerun_from_saved_labels(body: RerunIn):
        if not body.confirm:
            raise HTTPException(
                status_code=400,
                detail="Confirmation required: set confirm=true to run a new evaluation.",
            )
        rows = _load_label_rows(res_dir, body.split)
        if not rows:
            raise HTTPException(status_code=404, detail=f"Saved labels for split '{body.split}' not found.")
        if body.limit:
            rows = rows[: body.limit]
        labels = _rows_to_query_labels(rows, lam=body.lambda_cost)
        ev = evaluate(labels, pipeline.router, min_confidence=body.min_confidence)

        ts = datetime.now(timezone.utc)
        out_dir = res_dir / "ui_runs"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"run_{ts.strftime('%Y%m%d_%H%M%S_%f')}.json"
        record = {
            "source_badge": "live_run",
            "timestamp_utc": ts.isoformat(),
            "label": body.label or f"{body.split}-lam{body.lambda_cost}",
            "split": body.split,
            "n_queries": len(labels),
            "lambda_cost": body.lambda_cost,
            "min_confidence": body.min_confidence,
            "router_type": getattr(pipeline.router, "router_type", None) if pipeline.router is not None else None,
            "evaluation": ev,
            "output_file": str(out_path),
        }
        out_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        return record

    return api
