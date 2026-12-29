"""Generate the tiny demo dataset in data/demo (corpus.jsonl, queries.jsonl, qrels.tsv).

It exists for smoke tests and for trying the API quickly. It is far too small for any
scientific claim - use a BEIR dataset for real experiments (see README).
"""

from __future__ import annotations

import json
from pathlib import Path

DOCS = {
    # --- lexical search ---
    "bm25-1": ("Okapi BM25", "BM25 is a ranking function that scores documents by term frequency, inverse document frequency and document length normalisation. Its parameters k1 and b control term frequency saturation and length normalisation."),
    "bm25-2": ("Inverted index", "An inverted index maps every term to the list of documents that contain it, which lets lexical search engines answer queries without scanning the whole collection."),
    "bm25-3": ("TF-IDF weighting", "TF-IDF weights a term by how often it appears in a document and downweights terms that appear in many documents, so rare words carry more signal."),
    "bm25-4": ("Stemming and stopwords", "Stemming reduces words such as running and runs to a common root, and stopword removal drops very frequent function words before indexing text."),
    # --- dense retrieval ---
    "dense-1": ("Dense retrieval", "Dense retrieval encodes queries and passages into vectors with a neural bi-encoder and finds the nearest passages by cosine similarity, which captures meaning beyond exact word overlap."),
    "dense-2": ("Approximate nearest neighbour search", "Approximate nearest neighbour indexes such as HNSW and IVF make vector search fast on millions of embeddings by trading a little recall for speed."),
    "dense-3": ("Sentence embeddings", "Sentence embedding models are trained with contrastive learning so that paraphrases land close together in vector space."),
    "dense-4": ("Hybrid retrieval", "Hybrid retrieval fuses lexical scores from BM25 with dense similarity scores, for example with reciprocal rank fusion, to combine exact matching with semantic matching."),
    # --- reranking ---
    "rerank-1": ("Cross-encoder reranking", "A cross-encoder reads the query and a candidate passage together in one transformer pass and outputs a relevance score, which is more accurate but much slower than a bi-encoder."),
    "rerank-2": ("Retrieve then rerank", "Retrieve-then-rerank pipelines first fetch a few dozen candidates with a cheap retriever such as BM25 and then reorder them with an expensive neural reranker."),
    "rerank-3": ("Reranker latency", "Running a large reranker on every query adds hundreds of milliseconds of latency, so systems look for ways to skip reranking when it does not help."),
    "rerank-4": ("Query routing", "Adaptive routing predicts for each query whether no reranker, a light reranker or a heavy reranker gives the best trade-off between ranking quality and latency."),
    # --- chunking ---
    "chunk-1": ("Document chunking", "Chunking splits long documents into passages of a few hundred tokens so that retrieval returns focused context instead of entire files."),
    "chunk-2": ("Overlapping windows", "Overlapping chunk windows prevent a sentence that straddles a boundary from losing the context that makes it understandable."),
    "chunk-3": ("Semantic chunking", "Semantic chunking places boundaries where the topic changes, using embedding similarity between neighbouring sentences."),
    "chunk-4": ("Chunk size trade-off", "Small chunks improve precision but lose context, while large chunks keep context but dilute the relevant sentence and use more of the prompt budget."),
    # --- grounding ---
    "ground-1": ("Hallucination", "Hallucination is when a language model states fluent but unsupported or false information, a common failure when it answers without evidence."),
    "ground-2": ("Grounded generation", "Grounded generation instructs the model to answer only from retrieved passages and to cite them, so users can verify every claim."),
    "ground-3": ("Citations", "Attaching citations to generated answers lets readers check the source passage and helps detect unsupported statements."),
    "ground-4": ("Abstention", "A trustworthy RAG system should say it does not know when the retrieved context does not contain the answer instead of guessing."),
    # --- tokenization ---
    "tok-1": ("Subword tokenization", "Subword tokenizers such as byte pair encoding split rare words into smaller pieces so the vocabulary stays small while any word can be represented."),
    "tok-2": ("WordPiece", "WordPiece builds its vocabulary by merging symbol pairs that maximise the likelihood of the training data and is used by BERT."),
    "tok-3": ("Context window", "The context window is the maximum number of tokens a language model can read at once, which limits how many retrieved passages fit in a prompt."),
    "tok-4": ("Out-of-vocabulary words", "Word-level vocabularies map unseen words to an unknown token, an issue that subword and byte-level tokenization largely removes."),
    # --- transformers ---
    "trf-1": ("Self-attention", "Self-attention lets every token weigh every other token in the sequence when building its representation, using queries, keys and values."),
    "trf-2": ("BERT", "BERT is a bidirectional transformer encoder pretrained with masked language modelling and fine-tuned for classification, tagging and ranking tasks."),
    "trf-3": ("Fine-tuning", "Fine-tuning adapts a pretrained language model to a downstream task by continuing training on a smaller labelled dataset with a low learning rate."),
    "trf-4": ("Positional encoding", "Transformers add positional encodings to token embeddings because attention alone has no notion of word order."),
    # --- evaluation ---
    "eval-1": ("nDCG", "Normalised discounted cumulative gain rewards placing highly relevant documents near the top of a ranking by discounting gains logarithmically with rank."),
    "eval-2": ("Mean reciprocal rank", "Mean reciprocal rank averages the inverse rank of the first relevant result across queries and focuses on how quickly a user finds one good answer."),
    "eval-3": ("Recall at k", "Recall at k measures the fraction of all relevant documents that appear among the top k retrieved results."),
    "eval-4": ("BEIR benchmark", "BEIR is a heterogeneous benchmark for zero-shot information retrieval that covers datasets such as NFCorpus, FiQA, SciFact and ArguAna."),
}

# (query text, {doc id: graded relevance})
QUERIES = [
    ("okapi bm25 term frequency saturation parameters", {"bm25-1": 2}),
    ("how does an inverted index speed up search", {"bm25-2": 2, "bm25-1": 1}),
    ("downweight common words by document frequency", {"bm25-3": 2, "bm25-1": 1}),
    ("find results by meaning instead of exact words", {"dense-1": 2, "dense-3": 1, "dense-4": 1}),
    ("fast vector search over millions of embeddings", {"dense-2": 2, "dense-1": 1}),
    ("combine keyword scores with embedding scores", {"dense-4": 2, "dense-1": 1, "bm25-1": 1}),
    ("model that reads query and passage together", {"rerank-1": 2, "rerank-2": 1}),
    ("two stage pipeline cheap retriever then neural reorder", {"rerank-2": 2, "rerank-1": 1}),
    ("why is reranking every query slow", {"rerank-3": 2, "rerank-1": 1, "rerank-4": 1}),
    ("choose reranker per query to save latency", {"rerank-4": 2, "rerank-3": 1}),
    ("split long documents into passages", {"chunk-1": 2, "chunk-4": 1}),
    ("overlap between neighbouring chunks", {"chunk-2": 2, "chunk-1": 1}),
    ("chunk boundaries where topic changes", {"chunk-3": 2, "chunk-1": 1}),
    ("language model makes up false facts", {"ground-1": 2, "ground-2": 1}),
    ("answer only from retrieved passages and cite them", {"ground-2": 2, "ground-3": 1}),
    ("system should say I do not know", {"ground-4": 2, "ground-2": 1}),
    ("byte pair encoding rare words", {"tok-1": 2, "tok-4": 1}),
    ("how many tokens can a model read at once", {"tok-3": 2}),
    ("bert vocabulary merge symbol pairs", {"tok-2": 2, "trf-2": 1}),
    ("tokens weigh each other queries keys values", {"trf-1": 2, "trf-4": 1}),
    ("bidirectional encoder masked language modelling", {"trf-2": 2, "trf-3": 1}),
    ("ranking metric discounting by position", {"eval-1": 2, "eval-2": 1}),
    ("rank of the first relevant result averaged over queries", {"eval-2": 2, "eval-1": 1}),
    ("zero-shot retrieval benchmark nfcorpus scifact", {"eval-4": 2, "eval-3": 1}),
]


def main() -> None:
    out = Path(__file__).resolve().parent.parent / "data" / "demo"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "corpus.jsonl", "w", encoding="utf-8") as f:
        for doc_id, (title, text) in DOCS.items():
            f.write(json.dumps({"_id": doc_id, "title": title, "text": text}, ensure_ascii=False) + "\n")
    with open(out / "queries.jsonl", "w", encoding="utf-8") as fq, open(out / "qrels.tsv", "w", encoding="utf-8") as fr:
        fr.write("query-id\tcorpus-id\tscore\n")
        for n, (text, rels) in enumerate(QUERIES, start=1):
            qid = f"q{n:02d}"
            fq.write(json.dumps({"_id": qid, "text": text}) + "\n")
            for doc_id, rel in rels.items():
                assert doc_id in DOCS, doc_id
                fr.write(f"{qid}\t{doc_id}\t{rel}\n")
    print(f"wrote {len(DOCS)} docs and {len(QUERIES)} queries to {out}")


if __name__ == "__main__":
    main()
