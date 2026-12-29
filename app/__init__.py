"""Adaptive Re-Ranking RAG service (FastAPI).

Implements the query-level routing idea of "Adaptive Re-Ranking" (arXiv:2606.25249):
a cheap router picks, per query, between BM25 only, a light reranker or a heavy
reranker, trading effectiveness (nDCG/MRR) against latency.
"""

__version__ = "0.1.0"
