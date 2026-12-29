"""Inspect score direction and pair truncation on the feasibility sample."""

import json
import os
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["HF_HUB_OFFLINE"] = "1"

from app.bm25 import BM25Index
from app.datasets import load_corpus, load_qrels, load_queries
from app.metrics import ndcg_at_k, mrr_at_k
from app.rerankers import CrossEncoderReranker

directory = ROOT / "data" / "nfcorpus"
corpus = load_corpus(directory / "corpus.jsonl")
queries = load_queries(directory / "queries.jsonl")
qrels = load_qrels(directory / "qrels" / "test.tsv")
query_ids = sorted(qrels)[:20]
texts = [f"{doc['title']} {doc['text']}".strip() for doc in corpus]
index = BM25Index()
index.build(texts)
model = CrossEncoderReranker("BAAI/bge-reranker-v2-m3", device="cuda", batch_size=8, max_length=512, fp16=True)
encoder = model._load()
normal_ndcg, reverse_ndcg, normal_mrr, reverse_mrr = [], [], [], []
truncated = total = 0
for query_id in query_ids:
    query = queries[query_id]
    candidates = index.search(query, 50)
    documents = [texts[index_value] for index_value, _ in candidates]
    lengths = [len(encoder.tokenizer(query, doc, truncation=False)["input_ids"]) for doc in documents]
    total += len(lengths)
    truncated += sum(length > 512 for length in lengths)
    scores = model.score(query, documents)
    ranked = [(corpus[candidate[0]]["id"], score) for candidate, score in zip(candidates, scores)]
    descending = sorted(ranked, key=lambda item: -item[1])
    ascending = sorted(ranked, key=lambda item: item[1])
    normal_ndcg.append(ndcg_at_k(descending, qrels[query_id]))
    reverse_ndcg.append(ndcg_at_k(ascending, qrels[query_id]))
    normal_mrr.append(mrr_at_k(descending, qrels[query_id]))
    reverse_mrr.append(mrr_at_k(ascending, qrels[query_id]))
print(json.dumps({"query_ids": query_ids, "candidate_pairs": total, "pairs_over_512_tokens": truncated,
                  "descending_mean_ndcg": statistics.mean(normal_ndcg),
                  "ascending_mean_ndcg": statistics.mean(reverse_ndcg),
                  "descending_mean_mrr": statistics.mean(normal_mrr),
                  "ascending_mean_mrr": statistics.mean(reverse_mrr)}))
