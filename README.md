# Adaptive Re-Ranking RAG API

A FastAPI service that implements the idea of **"Adaptive Re-Ranking"**
([arXiv:2606.25249](https://arxiv.org/abs/2606.25249), June 2026; paper code:
[emirkaan5/adaptive-reranker](https://github.com/emirkaan5/adaptive-reranker)) inside a complete RAG
pipeline.

**The idea.** Running a heavy cross-encoder reranker on every query is wasteful: for many queries BM25 alone
is already good enough. A small *router* looks at the query text and picks the cheapest pipeline that is
still good enough:

| class | pipeline                           |
|-------|------------------------------------|
| 0     | BM25 only                          |
| 1     | BM25 → light reranker (MiniLM-L6)  |
| 2     | BM25 → heavy reranker (BGE-v2-m3)  |

```
query ──► BM25 top-50 ──► router(query text) ──► [none | light | heavy] ──► top-k ──► generator ──► answer + sources
                              ▲
        trained on labels:  label(q) = argmax_m  utility_m(q)
        eff_m(q)  = ½·nDCG@10 + ½·MRR@10
        util_m(q) = (1−λ)·eff_m(q) + λ·(1 − lat_m(q) / max_j lat_j(q)),   λ = 0.05
```

## What is in this repo (and where it comes from)

| Part | Source |
|------|--------|
| BM25 retrieval, rerank stage, API, generation | implemented here |
| Utility-based labeling, router training, held-out evaluation | implemented here, following the paper's description |
| Router | `TfidfLogRegRouter` (default, fast) and `BertRouter` (the paper's bert-base-uncased router) |
| Rerankers | `cross-encoder` backend = paper's models; `lexical` backend = scikit-learn stand-ins for offline use |
| Optional confidence fallback | **extension**, not in the paper (the paper lists it as future work) |

No code was copied from the paper's repository (it is GPLv3); only the metric definitions were followed.

### Deliberate differences from the paper's public labeling repo
* Latency is normalised **per query** against the slowest pipeline for that query (as the paper's formula says);
  the public repo normalises by dataset-level mean latencies.
* A reranking pipeline's latency is **BM25 time + reranking time** (a complete pipeline).
* Ties in utility go to the cheaper pipeline (the paper does not state a tie rule).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt          # API + tests (lexical rerankers, no downloads)
pytest -q                                    # 32 tests

CORPUS_PATH=data/demo/corpus.jsonl uvicorn app.main:app --reload
# open http://127.0.0.1:8000/docs  (interactive Swagger UI)
```

Use the paper's neural models (downloads from Hugging Face on first request, GPU recommended):

```bash
pip install -r requirements-models.txt
RERANKER_BACKEND=cross-encoder uvicorn app.main:app
```

Answer generation with any OpenAI-compatible server (OpenAI, vLLM, Ollama, LM Studio…):

```bash
export LLM_BASE_URL=https://api.openai.com/v1 LLM_API_KEY=sk-... LLM_MODEL=gpt-4o-mini
```
Without `LLM_BASE_URL` the `/ask` endpoint returns an extractive answer (best-matching sentences + citations).

## Endpoints

| Method & path | Purpose |
|---------------|---------|
| `GET /health` | status, #documents, backend, whether a router is loaded |
| `POST /documents` | add/upsert documents `{documents:[{id?,title?,text}], replace?}` |
| `DELETE /documents` | clear the index |
| `POST /search` | `{query, top_k, strategy: auto\|bm25\|light\|heavy}` → hits + chosen route + timings |
| `POST /ask` | same retrieval, then generation → `{answer, sources, route}` |
| `POST /route` | which pipeline would the router choose? (no retrieval) |
| `POST /router/fit` | label queries with the utility rule, train the router, report held-out results |
| `POST /evaluate` | BM25 / light / heavy / oracle / adaptive on given queries (nDCG@10, MRR@10, latency) |

```bash
curl -X POST localhost:8000/search -H 'content-type: application/json' \
  -d '{"query":"why is reranking every query slow","top_k":3}'
```

`strategy:"auto"` uses the router; before one is trained it falls back to `DEFAULT_STRATEGY` (`light`) and the
response says `"source":"default"`.

### Training the router through the API
`POST /router/fit` takes `{queries:[{id,text}], qrels:{qid:{docid:rel}}, lambda_cost?, test_size?, seed?, save?}`.
It runs all three pipelines on every judged query, builds the labels, trains on a 75 % split and returns the
held-out evaluation. `save:true` writes the router to `ROUTER_PATH`, which is loaded again at startup.

## Reproducing the paper's experiment

```bash
python scripts/run_experiment.py --data data/demo                                   # smoke test
# real run: unzip a BEIR dataset (e.g. nfcorpus) so it has corpus.jsonl, queries.jsonl, qrels/test.tsv
python scripts/run_experiment.py --data ~/beir/nfcorpus --backend cross-encoder --save-router models/router.joblib
```
It writes a per-query labels CSV and prints a table for BM25 / light / heavy / oracle / adaptive.
For a faithful reproduction train the router on many labelled queries (the paper uses ~300k BEIR training
queries) – a single dataset's test queries are enough to try the code, not to reproduce the numbers.

## Configuration (environment variables)

`RERANKER_BACKEND` (`lexical`|`cross-encoder`), `LIGHT_MODEL`, `HEAVY_MODEL`, `DEVICE`, `RERANKER_BATCH_SIZE` (50),
`RERANKER_MAX_LENGTH` (512), `RERANKER_FP16` (`0`|`1`), `TOP_K_RETRIEVE` (50), `LAMBDA_COST` (0.05),
`DEFAULT_STRATEGY` (`light`), `MIN_CONFIDENCE` (0 = off), `ROUTER_PATH`, `CORPUS_PATH`,
`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`, `LLM_TIMEOUT`.

## NFCorpus Experiment Results (official splits, zero leakage)

Evaluated on an **NVIDIA GeForce RTX 5050 Laptop GPU** (7.93 GiB VRAM), Python `3.12.9`, PyTorch `2.11.0+cu128`,
`transformers 5.27.1`, `sentence-transformers 6.3.0`, offline Hugging Face cache, `top_k_retrieve=50`, `max_length=512`,
`batch_size=16`, `fp16=True`, `λ=0.05`.

Official BEIR NFCorpus splits (`3,633` docs, zero overlap across splits):
* `train`: `2,590` queries (`bm25=1,653`, `light=681`, `heavy=256`; `116` zero-candidate)
* `dev`: `324` queries (`bm25=204`, `light=82`, `heavy=38`; `20` zero-candidate)
* `test`: `323` queries (`bm25=199`, `light=91`, `heavy=33`; `15` zero-candidate)

Model load / peak VRAM during labeling: `MiniLM-L-6-v2` `0.47s` / `0.121 GiB`; `bge-reranker-v2-m3` `3.91s` / `2.600 GiB`.

Held-out `test` split (`n=323`):

| Strategy | nDCG@10 | MRR@10 | mean ms | median ms | route dist (bm25/light/heavy) |
|---|---:|---:|---:|---:|---|
| BM25 | 0.3240 | 0.5230 | 0.090 | 0.051 | 323 / 0 / 0 |
| Light (MiniLM-L6 fp16) | 0.3534 | 0.5890 | 40.076 | 50.773 | 0 / 323 / 0 |
| Heavy (BGE-v2-m3 fp16) | 0.3453 | 0.5532 | 496.468 | 654.389 | 0 / 0 / 323 |
| Oracle | 0.3815 | 0.6494 | 73.686 | 0.180 | 199 / 91 / 33 |
| Adaptive — TF-IDF (seed 2) | 0.3455 | 0.5531 | 200.371 | 49.511 | 149 / 82 / 92 (acc 0.452) |
| Adaptive — BERT (seed 0) | 0.3397 | 0.5470 | 59.481 | 6.200 | 245 / 56 / 22 (acc 0.594) |

* Multi-seed stability: TF-IDF (5 seeds `0–4`) `nDCG@10 = 0.3476 ± 0.0022`, `acc = 0.4619 ± 0.0141`;
  BERT (3 seeds `0–2`, 6 epochs) `nDCG@10 = 0.3433 ± 0.0032`, `acc = 0.5325 ± 0.0550`.
* Router overhead: TF-IDF `0.203 ms` mean / `0.196 ms` median; BERT `6.495 ms` mean / `6.503 ms` median.
* Paired significance on held-out `nDCG@10` (10,000 bootstrap resamples / Wilcoxon):
  * BERT vs. BM25: `+0.0157` (`p < 0.0001` / `p = 0.00039`); BERT vs. Heavy: `-0.0057` (`p = 0.30` / `p = 0.47`, **105.5× lower median latency**, **8.3× lower mean latency**).
  * TF-IDF vs. BM25: `+0.0215` (`p < 0.0001` / `p = 0.00093`); TF-IDF vs. Heavy: `+0.0001` (`p = 0.995` / `p = 0.88`).

```powershell
# Double-click in File Explorer or run from PowerShell (opens http://127.0.0.1:8000/ui/ automatically):
.\run_ui.bat
.\run_ui.bat 8001
```
*(Console messages in `run_ui.bat` are English/ASCII for `cmd.exe` compatibility; Persian instructions remain in `GUIDE_FA.md`.)*

Commands used:
```bash
python scripts/run_nfcorpus_full.py --batch-size 16 --max-length 512 --fp16 --offline
python scripts/train_and_eval.py --with-bert --bert-epochs 6 --bert-seeds 0,1,2 --offline
```
Outputs: `results/nfcorpus_full/{labels_train,labels_dev,labels_test}.csv`, `results/nfcorpus_full/provenance.json`,
`results/nfcorpus_eval.json`, `models/tfidf_router.joblib`, `models/bert_router/`.

## Verification status — read before relying on it

Verified:
* Automated tests: `pytest -q` → **38 passed**.
* Real neural cross-encoder labeling and evaluation on official BEIR NFCorpus splits (`train`/`dev`/`test`), both `TfidfLogRegRouter` and `BertRouter` (`bert-base-uncased`), persisted and loaded via type-dispatched `load_router()`.
* Live `uvicorn` smoke check with `RERANKER_BACKEND=cross-encoder`, `RERANKER_FP16=1`, `CORPUS_PATH=data/nfcorpus/corpus.jsonl`, and `ROUTER_PATH=models/bert_router`: verified `/health` (`router_loaded: true`, `router_type: "bert"`, `router_mode: "trained"`), `/route`, `/search`, `/ask` (extractive), and `422` validation error.

**Not verified**: live remote OpenAI-compatible LLM endpoint (only mocked HTTP transport was tested).

## Limitations

* **Scale gap vs. paper:** the paper trains on **306,544** multi-domain BEIR queries; our NFCorpus experiment uses **2,590** train queries (over 100× smaller, single biomedical domain; downsampled BERT training set = `768` queries).
* **Truncation:** `max_length=512` truncates long query–document pairs (88/614 = 14.3% on the 20-query feasibility sample).
* **Zero-candidate BM25 queries:** `151/3,237` NFCorpus queries (`116` train / `20` dev / `15` test, e.g., `PLAIN-1098` `'eggnog'`) have zero lexical overlap with the corpus and skip reranking.
* **Hardware / timing:** wall-clock timings are hardware-specific and noisy; label on the hardware you deploy on.
* **Differences from `_reference/`:** we follow paper Eq. (1)–(2) with per-query latency normalization and full-pipeline latency (`bm25 + rerank`), whereas `_reference/` uses dataset-mean latency, excludes BM25 time from rerankers, and drops the `(1−λ)` factor on `eff`.
* **Router persistence:** `TfidfLogRegRouter` artifacts use `joblib`/pickle — only load your own files.
