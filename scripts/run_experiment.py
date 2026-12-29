"""Reproduce the paper's experimental loop on a dataset folder, without the API.

    python scripts/run_experiment.py --data data/demo
    python scripts/run_experiment.py --data /path/to/beir/nfcorpus --backend cross-encoder

The folder must contain corpus.jsonl and queries.jsonl plus qrels.tsv (demo) or
qrels/test.tsv (unzipped BEIR dataset).

Outputs: a labels CSV (one row per query), a results table printed to stdout and,
optionally, the trained router (--save-router) for ROUTER_PATH.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import Settings  # noqa: E402
from app.datasets import load_dataset_dir  # noqa: E402
from app.experiments import collect_runs, fit_router, label_runs, labels_to_rows  # noqa: E402
from app.pipeline import AdaptivePipeline, RagIndex  # noqa: E402
from app.rerankers import build_rerankers  # noqa: E402
from app.router import TfidfLogRegRouter  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="dataset folder")
    ap.add_argument("--qrels", default=None, help="qrels file relative to --data (default: auto-detect)")
    ap.add_argument("--train-qrels", default=None, help="official train qrels relative to --data (disables random split)")
    ap.add_argument("--dev-qrels", default=None, help="official dev qrels relative to --data (optional)")
    ap.add_argument("--test-qrels", default=None, help="official test qrels relative to --data (disables random split)")
    ap.add_argument("--backend", default="lexical", choices=["lexical", "cross-encoder"])
    ap.add_argument("--fp16", action="store_true", help="use fp16 for cross-encoder backend")
    ap.add_argument("--batch-size", type=int, default=50)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--lambda-cost", type=float, default=0.05)
    ap.add_argument("--top-k-retrieve", type=int, default=50)
    ap.add_argument("--test-size", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-queries", type=int, default=None, help="use only the first N judged queries")
    ap.add_argument("--labels-out", default="labels.csv")
    ap.add_argument("--save-router", default=None)
    args = ap.parse_args()

    settings = Settings(
        reranker_backend=args.backend,
        lambda_cost=args.lambda_cost,
        top_k_retrieve=args.top_k_retrieve,
        reranker_batch_size=args.batch_size,
        reranker_max_length=args.max_length,
        reranker_fp16=args.fp16,
    )
    if args.train_qrels and args.test_qrels:
        from app.datasets import load_corpus, load_qrels, load_queries
        from app.experiments import evaluate

        data_dir = Path(args.data)
        corpus = load_corpus(data_dir / "corpus.jsonl")
        queries = load_queries(data_dir / "queries.jsonl")
        tr_qrels = load_qrels(data_dir / args.train_qrels)
        te_qrels = load_qrels(data_dir / args.test_qrels)
        dv_qrels = load_qrels(data_dir / args.dev_qrels) if args.dev_qrels else {}
        assert not (set(tr_qrels) & set(te_qrels)), "train and test qrels overlap!"
        assert not (set(tr_qrels) & set(dv_qrels)), "train and dev qrels overlap!"
        assert not (set(dv_qrels) & set(te_qrels)), "dev and test qrels overlap!"

        index = RagIndex()
        for d in corpus:
            index.add(d["text"], d["title"], d["id"])
        pipeline = AdaptivePipeline(index, build_rerankers(settings), settings)
        tr_labels = label_runs(collect_runs(pipeline, {q: queries[q] for q in sorted(tr_qrels) if q in queries}, tr_qrels), tr_qrels, args.lambda_cost)
        te_labels = label_runs(collect_runs(pipeline, {q: queries[q] for q in sorted(te_qrels) if q in queries}, te_qrels), te_qrels, args.lambda_cost)
        rows = labels_to_rows(tr_labels)
        with open(args.labels_out, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        router = TfidfLogRegRouter(seed=args.seed)
        fit_info = router.fit([l.query for l in tr_labels], [l.label for l in tr_labels])
        ev = evaluate(te_labels, router, settings.min_confidence)
        print(f"official splits: train={len(tr_labels)}  test={len(te_labels)}  fit={json.dumps(fit_info)}")
        print(f"\nHeld-out test results on {ev['n_queries']} queries")
        print(f"{'pipeline':10s} {'nDCG@10':>8s} {'MRR@10':>8s} {'mean ms':>9s} {'median ms':>10s}")
        for name, s in ev["strategies"].items():
            print(f"{name:10s} {s['ndcg@10']:8.4f} {s['mrr@10']:8.4f} {s['mean_latency_ms']:9.3f} {s['median_latency_ms']:10.3f}")
        print(f"oracle labels : {ev['oracle_distribution']}")
        print(f"router choices: {ev['adaptive_distribution']}  (agreement with oracle: {ev['router_accuracy_vs_oracle']})")
        if args.save_router:
            router.save(args.save_router)
            print(f"router saved -> {args.save_router}")
        return

    corpus, queries, qrels = load_dataset_dir(args.data, args.qrels)
    if args.max_queries:
        queries = dict(list([(q, t) for q, t in queries.items() if q in qrels])[: args.max_queries])

    index = RagIndex()
    for d in corpus:
        index.add(d["text"], d["title"], d["id"])
    pipeline = AdaptivePipeline(index, build_rerankers(settings), settings)
    print(f"{len(corpus)} documents, {len(queries)} queries, backend={args.backend}, lambda={args.lambda_cost}")

    runs = collect_runs(pipeline, queries, qrels)
    labels = label_runs(runs, qrels, args.lambda_cost)
    rows = labels_to_rows(labels)
    with open(args.labels_out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} labelled queries -> {args.labels_out}")

    router = TfidfLogRegRouter(seed=args.seed)
    report = fit_router(router, labels, args.test_size, args.seed, settings.min_confidence)
    print(f"\ntrain={report['n_train']}  test={report['n_test']}  fit={json.dumps(report['fit'])}")

    ev = report.get("test_evaluation")
    if ev is None:
        print("(too few queries for a held-out split; no evaluation printed)")
    else:
        print(f"\nHeld-out results on {ev['n_queries']} queries")
        print(f"{'pipeline':10s} {'nDCG@10':>8s} {'MRR@10':>8s} {'mean ms':>9s} {'median ms':>10s}")
        for name, s in ev["strategies"].items():
            print(f"{name:10s} {s['ndcg@10']:8.4f} {s['mrr@10']:8.4f} {s['mean_latency_ms']:9.3f} {s['median_latency_ms']:10.3f}")
        print(f"oracle labels : {ev['oracle_distribution']}")
        print(f"router choices: {ev['adaptive_distribution']}  (agreement with oracle: {ev['router_accuracy_vs_oracle']})")

    if args.save_router:
        router.save(args.save_router)
        print(f"router saved -> {args.save_router}")


if __name__ == "__main__":
    main()
