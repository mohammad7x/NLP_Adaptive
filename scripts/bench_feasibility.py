"""Run a small, timed NFCorpus feasibility check using the real rerankers."""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["HF_HUB_OFFLINE"] = "1"

import sentence_transformers
import torch
import transformers

from app.bm25 import BM25Index
from app.datasets import load_corpus, load_qrels, load_queries
from app.rerankers import CrossEncoderReranker
from app.metrics import ndcg_at_k, mrr_at_k

URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip"
MODELS = {
    "light": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "heavy": "BAAI/bge-reranker-v2-m3",
}


def dataset_path() -> Path:
    data = ROOT / "data"
    dataset = data / "nfcorpus"
    if (dataset / "qrels" / "test.tsv").is_file():
        return dataset
    archive = data / "nfcorpus.zip"
    subprocess.run(["curl.exe", "-fL", "--retry", "2", "-o", str(archive), URL], check=True)
    with zipfile.ZipFile(archive) as source:
        for member in source.infolist():
            if not (data / member.filename).resolve().is_relative_to(data.resolve()):
                raise ValueError(f"Unsafe archive member: {member.filename}")
        source.extractall(data)
    return dataset


def elapsed_ms(function):
    torch.cuda.synchronize()
    start = time.perf_counter()
    function()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000


def report(emit, name, rows):
    for row in rows:
        emit({"type": "query", "strategy": name, **row})
    for subset, selected in (("all", rows), ("nonempty", [row for row in rows if row["candidates"]])):
        if selected:
            medians = [row["median_ms"] for row in selected]
            emit({"type": "summary", "strategy": name, "subset": subset, "count": len(selected),
                  "mean_of_query_medians_ms": statistics.mean(medians),
                  "median_of_query_medians_ms": statistics.median(medians),
                  "mean_ndcg_at_10": statistics.mean(row["ndcg_at_10"] for row in selected),
                  "mean_mrr_at_10": statistics.mean(row["mrr_at_10"] for row in selected)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if min(args.batch_size, args.max_length, args.repeats) < 1:
        parser.error("batch size, max length and repeats must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark")

    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    output = results / f"feasibility_{datetime.now():%Y%m%d_%H%M%S}.jsonl"
    stream = output.open("x", encoding="utf-8")

    def emit(record):
        line = json.dumps(record, ensure_ascii=False)
        print(line, flush=True)
        stream.write(line + "\n")
        stream.flush()

    original_stderr = sys.stderr

    class LoggedStderr:
        def write(self, message):
            original_stderr.write(message)
            if message.strip():
                stream.write(json.dumps({"type": "stderr", "message": message}, ensure_ascii=False) + "\n")
                stream.flush()
            return len(message)

        def flush(self):
            original_stderr.flush()
            stream.flush()

        def isatty(self):
            return original_stderr.isatty()

    sys.stderr = LoggedStderr()

    emit({"type": "configuration", "python": platform.python_version(), "torch": torch.__version__,
                      "cuda": torch.version.cuda, "transformers": transformers.__version__,
                      "sentence_transformers": sentence_transformers.__version__,
                      "device": torch.cuda.get_device_name(0), "batch_size": args.batch_size,
                      "max_length": args.max_length, "repeats": args.repeats,
                      "top_k": 50, "model_loading": "Hugging Face offline cache only", "output": str(output)})
    directory = dataset_path()
    corpus = load_corpus(directory / "corpus.jsonl")
    queries = load_queries(directory / "queries.jsonl")
    qrels = load_qrels(directory / "qrels" / "test.tsv")
    test_ids = sorted(qrels)[:20]
    if len(test_ids) != 20 or any(query_id not in queries for query_id in test_ids):
        raise ValueError("Expected at least 20 test queries with matching query texts")
    texts = [f"{doc['title']} {doc['text']}".strip() for doc in corpus]
    index = BM25Index()
    start = time.perf_counter()
    index.build(texts)
    emit({"type": "data", "corpus_size": len(texts), "query_selection": "first 20 test query ids sorted lexicographically",
          "query_ids": test_ids, "index_build_ms": (time.perf_counter() - start) * 1000,
          "train_queries": len(load_qrels(directory / "qrels" / "train.tsv")),
          "dev_queries": len(load_qrels(directory / "qrels" / "dev.tsv"))})

    def run(query, reranker=None):
        candidates = index.search(query, 50)
        if reranker and candidates:
            scores = reranker.score(query, [texts[doc_index] for doc_index, _ in candidates])
            return [(corpus[candidate[0]]["id"], float(score)) for candidate, score in
                    sorted(zip(candidates, scores), key=lambda item: -item[1])]
        return [(corpus[doc_index]["id"], score) for doc_index, score in candidates]

    counts = {qid: len(index.search(queries[qid], 50)) for qid in test_ids}
    emit({"type": "zero_candidates", "count": sum(count == 0 for count in counts.values()),
          "query_ids": [qid for qid in test_ids if counts[qid] == 0]})

    def measure(name, reranker=None):
        warmup_id = max(test_ids, key=counts.get)
        run(queries[warmup_id], reranker)
        rows = []
        for qid in test_ids:
            ranking = run(queries[qid], reranker)
            timings = [elapsed_ms(lambda: run(queries[qid], reranker)) for _ in range(args.repeats)]
            rows.append({"query_id": qid, "candidates": counts[qid], "repeats_ms": timings,
                         "median_ms": statistics.median(timings), "ndcg_at_10": ndcg_at_k(ranking, qrels[qid]),
                         "mrr_at_10": mrr_at_k(ranking, qrels[qid])})
        report(emit, name, rows)

    measure("bm25")
    for name, precision in (("light", "fp16"), ("heavy", "fp16"), ("heavy", "fp32")):
        model = MODELS[name]
        torch.cuda.reset_peak_memory_stats()
        reranker = CrossEncoderReranker(model, device="cuda", batch_size=args.batch_size,
                                       max_length=args.max_length, fp16=precision == "fp16")
        start = time.perf_counter()
        reranker._load()
        torch.cuda.synchronize()
        emit({"type": "model_load", "model": model, "precision": precision,
              "load_seconds": time.perf_counter() - start,
              "peak_vram_bytes_after_load": torch.cuda.max_memory_allocated()})
        measure("bm25+" + name + "_" + precision, reranker)
        emit({"type": "model_peak", "model": model, "precision": precision,
              "peak_vram_bytes": torch.cuda.max_memory_allocated()})
        del reranker
        gc.collect()
        torch.cuda.empty_cache()
    sys.stderr = original_stderr
    stream.close()


if __name__ == "__main__":
    main()
