"""Label official BEIR NFCorpus splits (train, dev, test) on GPU with real models.

Saves per-split CSVs and a provenance JSON so routers can be trained and evaluated
repeatedly without re-running the expensive cross-encoders.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=str(ROOT / "data" / "nfcorpus"))
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "nfcorpus_full"))
    ap.add_argument("--light-model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    ap.add_argument("--heavy-model", default="BAAI/bge-reranker-v2-m3")
    ap.add_argument("--top-k-retrieve", type=int, default=50)
    ap.add_argument("--eval-k", type=int, default=10)
    ap.add_argument("--lambda-cost", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--fp16", action="store_true", default=True)
    ap.add_argument("--no-fp16", dest="fp16", action="store_false")
    ap.add_argument("--offline", action="store_true", default=True)
    ap.add_argument("--limit-per-split", type=int, default=None, help="Optional cap for quick smoke tests")
    args = ap.parse_args()

    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"

    import sentence_transformers
    import torch
    import transformers

    from app.bm25 import BM25Index
    from app.datasets import load_corpus, load_qrels, load_queries
    from app.experiments import QueryRuns, label_runs, labels_to_rows
    from app.rerankers import CrossEncoderReranker
    from app.router import N_CLASSES, STRATEGIES

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for real NFCorpus GPU labeling")

    data_dir = Path(args.data)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    corpus = load_corpus(data_dir / "corpus.jsonl")
    queries = load_queries(data_dir / "queries.jsonl")
    split_qrels = {
        "train": load_qrels(data_dir / "qrels" / "train.tsv"),
        "dev": load_qrels(data_dir / "qrels" / "dev.tsv"),
        "test": load_qrels(data_dir / "qrels" / "test.tsv"),
    }

    # Strictly verify disjoint official splits (zero leakage).
    tr_ids, dv_ids, te_ids = set(split_qrels["train"]), set(split_qrels["dev"]), set(split_qrels["test"])
    assert not (tr_ids & dv_ids), f"train/dev overlap: {len(tr_ids & dv_ids)}"
    assert not (tr_ids & te_ids), f"train/test overlap: {len(tr_ids & te_ids)}"
    assert not (dv_ids & te_ids), f"dev/test overlap: {len(dv_ids & te_ids)}"

    selected: dict[str, list[str]] = {}
    for split, qr in split_qrels.items():
        qids = sorted(q for q in qr if q in queries)
        if args.limit_per_split:
            qids = qids[: args.limit_per_split]
        selected[split] = qids

    doc_ids = [d["id"] for d in corpus]
    texts = [f"{d['title']} {d['text']}".strip() for d in corpus]

    index = BM25Index()
    t0 = time.perf_counter()
    index.build(texts)
    index_build_ms = (time.perf_counter() - t0) * 1000
    print(f"Built BM25 index over {len(texts)} docs in {index_build_ms:.1f} ms", flush=True)

    all_items = [(split, qid) for split in ("train", "dev", "test") for qid in selected[split]]
    print(
        f"Total queries to label: {len(all_items)} "
        f"(train={len(selected['train'])}, dev={len(selected['dev'])}, test={len(selected['test'])})",
        flush=True,
    )

    # Stage 0: BM25 retrieval + timing
    cands_map: dict[str, list[tuple[int, float]]] = {}
    bm25_times: dict[str, float] = {}
    bm25_rankings: dict[str, list[tuple[str, float]]] = {}
    # Warm-up
    index.search(queries[all_items[0][1]], args.top_k_retrieve)
    t_stage = time.perf_counter()
    zero_cand_ids: dict[str, list[str]] = {"train": [], "dev": [], "test": []}
    for split, qid in all_items:
        qt = queries[qid]
        ts = time.perf_counter()
        cands = index.search(qt, args.top_k_retrieve)
        bm25_times[qid] = time.perf_counter() - ts
        cands_map[qid] = cands
        bm25_rankings[qid] = [(doc_ids[i], score) for i, score in cands[: args.eval_k]]
        if not cands:
            zero_cand_ids[split].append(qid)
    print(f"[bm25] done in {time.perf_counter() - t_stage:.1f}s (zero-cand: {sum(len(v) for v in zero_cand_ids.values())})", flush=True)

    rerank_rankings: dict[str, dict[str, list[tuple[str, float]]]] = {"light": {}, "heavy": {}}
    rerank_times: dict[str, dict[str, float]] = {"light": {}, "heavy": {}}
    model_stats: dict[str, dict] = {}

    # Stage 1 & 2: run each cross-encoder separately to keep VRAM low and allow larger batch size.
    for key, model_name in (("light", args.light_model), ("heavy", args.heavy_model)):
        torch.cuda.reset_peak_memory_stats()
        reranker = CrossEncoderReranker(
            model_name,
            device="cuda",
            batch_size=args.batch_size,
            max_length=args.max_length,
            fp16=args.fp16,
        )
        t_load = time.perf_counter()
        reranker._load()
        torch.cuda.synchronize()
        load_s = time.perf_counter() - t_load

        # Warm-up on first non-empty query
        for _, qid in all_items:
            if cands_map[qid]:
                reranker.score(queries[qid], [texts[i] for i, _ in cands_map[qid]])
                torch.cuda.synchronize()
                break

        print(f"[{key}] {model_name} loaded in {load_s:.2f}s (fp16={args.fp16}, bs={args.batch_size})", flush=True)
        t_stage = time.perf_counter()
        for n, (_, qid) in enumerate(all_items, start=1):
            cands = cands_map[qid]
            if not cands:
                rerank_rankings[key][qid] = []
                rerank_times[key][qid] = 0.0
                continue
            qt = queries[qid]
            docs = [texts[i] for i, _ in cands]
            torch.cuda.synchronize()
            ts = time.perf_counter()
            scores = reranker.score(qt, docs)
            torch.cuda.synchronize()
            dt = time.perf_counter() - ts
            rerank_times[key][qid] = dt
            order = sorted(range(len(cands)), key=lambda p: (-scores[p], p))
            rerank_rankings[key][qid] = [(doc_ids[cands[p][0]], float(scores[p])) for p in order[: args.eval_k]]
            if n % 250 == 0 or n == len(all_items):
                elapsed = time.perf_counter() - t_stage
                rate = n / max(elapsed, 1e-6)
                eta = (len(all_items) - n) / max(rate, 1e-6)
                print(f"  [{key}] {n}/{len(all_items)} ({elapsed:.1f}s elapsed, ~{eta:.1f}s left)", flush=True)

        peak_vram = torch.cuda.max_memory_allocated()
        model_stats[key] = {
            "model": model_name,
            "fp16": args.fp16,
            "batch_size": args.batch_size,
            "max_length": args.max_length,
            "load_seconds": round(load_s, 3),
            "stage_seconds": round(time.perf_counter() - t_stage, 3),
            "peak_vram_bytes": peak_vram,
            "peak_vram_gib": round(peak_vram / 1024**3, 3),
        }
        del reranker
        gc.collect()
        torch.cuda.empty_cache()

    # Label each split independently (complete-pipeline latency = bm25 + rerank).
    split_summaries: dict[str, dict] = {}
    for split in ("train", "dev", "test"):
        runs = [
            QueryRuns(
                qid=qid,
                query=queries[qid],
                rankings=[bm25_rankings[qid], rerank_rankings["light"][qid], rerank_rankings["heavy"][qid]],
                latencies=[
                    bm25_times[qid],
                    bm25_times[qid] + rerank_times["light"][qid],
                    bm25_times[qid] + rerank_times["heavy"][qid],
                ],
            )
            for qid in selected[split]
        ]
        labels = label_runs(runs, split_qrels[split], lam=args.lambda_cost, k=args.eval_k)
        rows = labels_to_rows(labels)
        csv_path = out_dir / f"labels_{split}.csv"
        _write_csv(csv_path, rows)
        dist = {STRATEGIES[c]: sum(l.label == c for l in labels) for c in range(N_CLASSES)}
        split_summaries[split] = {
            "queries": len(labels),
            "zero_candidates": len(zero_cand_ids[split]),
            "zero_candidate_ids": zero_cand_ids[split],
            "label_distribution": dist,
            "csv": str(csv_path),
        }
        print(f"[{split}] saved {len(rows)} rows -> {csv_path}  labels={dist}", flush=True)

    provenance = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "sentence_transformers": sentence_transformers.__version__,
        "device": torch.cuda.get_device_name(0),
        "data_dir": str(data_dir),
        "corpus_size": len(texts),
        "index_build_ms": round(index_build_ms, 2),
        "top_k_retrieve": args.top_k_retrieve,
        "eval_k": args.eval_k,
        "lambda_cost": args.lambda_cost,
        "latency_definition": "complete pipeline wall-clock seconds: bm25_time (+ rerank_time for light/heavy)",
        "utility_formula": "(1 - lam) * (0.5*nDCG@10 + 0.5*MRR@10) + lam * (1 - lat / max_lat_per_query)",
        "tie_rule": "cheaper class wins",
        "models": model_stats,
        "splits": split_summaries,
        "overlaps": {"train_dev": 0, "train_test": 0, "dev_test": 0},
    }
    prov_path = out_dir / "provenance.json"
    prov_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(f"Saved provenance -> {prov_path}", flush=True)


if __name__ == "__main__":
    main()
