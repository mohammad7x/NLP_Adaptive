"""Query routers: predict which of the three pipelines a query should use.

    class 0 = BM25 only     class 1 = BM25 + light reranker     class 2 = BM25 + heavy reranker

The paper fine-tunes ``bert-base-uncased`` as a 3-way classifier on the query text only.
``TfidfLogRegRouter`` is a fast, dependency-light default; ``BertRouter`` is the paper's
variant (needs torch + transformers).
"""

from __future__ import annotations

import json
import random
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

STRATEGIES = ("bm25", "light", "heavy")
N_CLASSES = len(STRATEGIES)


class QueryRouter(Protocol):
    router_type: str

    def fit(self, queries: Sequence[str], labels: Sequence[int]) -> dict: ...

    def predict_proba(self, query: str) -> list[float]: ...

    def save(self, path: str | Path) -> None: ...


def choose(probs: Sequence[float], min_confidence: float = 0.0) -> tuple[int, bool]:
    """argmax of the class probabilities. If ``min_confidence`` > 0 and the router is not
    confident enough, escalate to the heavy reranker (extension suggested in the paper's
    future work; disabled by default). Returns (label, escalated)."""
    label = int(np.argmax(probs))
    if min_confidence > 0 and max(probs) < min_confidence and label != N_CLASSES - 1:
        return N_CLASSES - 1, True
    return label, False


def downsample_to_minority(
    queries: Sequence[str], labels: Sequence[int], seed: int = 0, min_per_class: int = 5
) -> tuple[list[str], list[int]]:
    """Balance classes by down-sampling to the minority class (what the paper does).
    Skipped when the minority class is too small to leave a usable training set."""
    counts = Counter(labels)
    smallest = min(counts.values())
    if len(counts) < 2 or smallest < min_per_class:
        return list(queries), list(labels)
    rng = random.Random(seed)
    by_class: dict[int, list[int]] = {c: [] for c in counts}
    for i, c in enumerate(labels):
        by_class[c].append(i)
    keep: list[int] = []
    for idxs in by_class.values():
        keep.extend(rng.sample(idxs, smallest))
    keep.sort()
    return [queries[i] for i in keep], [labels[i] for i in keep]


class TfidfLogRegRouter:
    """TF-IDF (word 1-2-grams) + multinomial logistic regression on the query text."""

    router_type = "tfidf"

    def __init__(self, C: float = 1.0, balance: str = "downsample", seed: int = 0) -> None:
        self.C = C
        self.balance = balance
        self.seed = seed
        self._vec: TfidfVectorizer | None = None
        self._clf: LogisticRegression | None = None
        self._constant: int | None = None  # set when the training labels had a single class

    @property
    def is_fitted(self) -> bool:
        return self._constant is not None or self._clf is not None

    def fit(self, queries: Sequence[str], labels: Sequence[int]) -> dict:
        if len(queries) != len(labels) or not queries:
            raise ValueError("need the same, non-zero number of queries and labels")
        before = Counter(labels)
        if self.balance == "downsample":
            queries, labels = downsample_to_minority(queries, labels, seed=self.seed)
        after = Counter(labels)

        if len(after) == 1:
            self._constant = next(iter(after))
            self._vec = self._clf = None
        else:
            self._constant = None
            # keep 1-character tokens ("c", "5"): short queries must not yield an empty vocabulary
            self._vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")
            x = self._vec.fit_transform(queries)
            self._clf = LogisticRegression(C=self.C, max_iter=2000, random_state=self.seed)
            self._clf.fit(x, labels)

        preds = [int(np.argmax(self.predict_proba(q))) for q in queries]
        train_acc = float(np.mean([p == y for p, y in zip(preds, labels)]))
        return {
            "class_counts_before": {STRATEGIES[c]: before.get(c, 0) for c in range(N_CLASSES)},
            "class_counts_used": {STRATEGIES[c]: after.get(c, 0) for c in range(N_CLASSES)},
            "train_accuracy": train_acc,
        }

    def predict_proba(self, query: str) -> list[float]:
        if self._constant is not None:
            probs = [0.0] * N_CLASSES
            probs[self._constant] = 1.0
            return probs
        if self._clf is None or self._vec is None:
            raise RuntimeError("router is not fitted")
        raw = self._clf.predict_proba(self._vec.transform([query]))[0]
        probs = [0.0] * N_CLASSES  # classes absent from training get probability 0
        for cls, p in zip(self._clf.classes_, raw):
            probs[int(cls)] = float(p)
        return probs

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "router_type": self.router_type,
                "vec": self._vec,
                "clf": self._clf,
                "constant": self._constant,
                "C": self.C,
                "balance": self.balance,
                "seed": self.seed,
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> TfidfLogRegRouter:
        # joblib uses pickle: only load router files you created yourself.
        blob = joblib.load(path)
        if not isinstance(blob, dict):
            raise ValueError(f"Expected dict router artifact at {path}")
        router_type = blob.get("router_type", "tfidf")
        if router_type != cls.router_type:
            raise ValueError(f"Expected router_type {cls.router_type!r}, got {router_type!r}")
        router = cls(C=blob["C"], balance=blob.get("balance", "downsample"), seed=blob.get("seed", 0))
        router._vec, router._clf, router._constant = blob["vec"], blob["clf"], blob["constant"]
        return router


class BertRouter:
    """The paper's router: bert-base-uncased + 3-way classification head, query text only.

    Training setup from the paper: AdamW, lr 3e-5, 20 epochs, checkpoint chosen by
    validation accuracy, class balance by down-sampling.

    NOTE: written against the paper's description but NOT executed in the authoring
    sandbox (no torch / model downloads there). Treat it as untested until you run it.
    """

    router_type = "bert"

    def __init__(self, model_name: str = "bert-base-uncased", max_length: int = 64, device: str | None = None):
        self.model_name = model_name
        self.max_length = max_length
        self.device = device
        self._tok = None
        self._model = None

    @property
    def is_fitted(self) -> bool:
        return self._model is not None and self._tok is not None

    def _setup(self, source: str):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._tok = AutoTokenizer.from_pretrained(source)
        self._model = AutoModelForSequenceClassification.from_pretrained(source, num_labels=N_CLASSES).to(self.device)

    def _encode(self, texts: Sequence[str]):
        enc = self._tok(list(texts), padding="max_length", truncation=True, max_length=self.max_length, return_tensors="pt")
        return {k: v.to(self.device) for k, v in enc.items()}

    def _accuracy(self, queries: Sequence[str], labels: Sequence[int]) -> float:
        preds = [int(np.argmax(self.predict_proba(q))) for q in queries]
        return float(np.mean([p == y for p, y in zip(preds, labels)]))

    def fit(
        self, queries: Sequence[str], labels: Sequence[int], *, epochs: int = 20, lr: float = 3e-5,
        batch_size: int = 32, val_fraction: float = 0.1, seed: int = 0, balance: str = "downsample",
    ) -> dict:
        self._setup(self.model_name)
        torch = self._torch
        before = Counter(labels)
        if balance == "downsample":
            queries, labels = downsample_to_minority(queries, labels, seed=seed)
        rng = random.Random(seed)
        order = list(range(len(queries)))
        rng.shuffle(order)
        n_val = max(1, int(len(order) * val_fraction)) if len(order) >= 10 else 0
        val_idx, train_idx = order[:n_val], order[n_val:]
        tq, tl = [queries[i] for i in train_idx], [labels[i] for i in train_idx]
        vq, vl = [queries[i] for i in val_idx], [labels[i] for i in val_idx]

        opt = torch.optim.AdamW(self._model.parameters(), lr=lr)
        best_acc, best_state = -1.0, None
        for _ in range(epochs):
            self._model.train()
            perm = list(range(len(tq)))
            rng.shuffle(perm)
            for s in range(0, len(perm), batch_size):
                batch = perm[s : s + batch_size]
                enc = self._encode([tq[i] for i in batch])
                y = torch.tensor([tl[i] for i in batch], device=self.device)
                loss = self._model(**enc, labels=y).loss
                loss.backward()
                opt.step()
                opt.zero_grad()
            acc = self._accuracy(vq, vl) if vq else self._accuracy(tq, tl)
            if acc > best_acc:
                best_acc = acc
                best_state = {k: v.detach().cpu().clone() for k, v in self._model.state_dict().items()}
        if best_state is not None:
            self._model.load_state_dict(best_state)
        return {
            "class_counts_before": {STRATEGIES[c]: before.get(c, 0) for c in range(N_CLASSES)},
            "best_val_accuracy": best_acc,
        }

    def predict_proba(self, query: str) -> list[float]:
        torch = self._torch
        self._model.eval()
        with torch.no_grad():
            logits = self._model(**self._encode([query])).logits[0]
        return torch.softmax(logits, dim=-1).tolist()

    def save(self, path: str | Path) -> None:
        out = Path(path)
        out.mkdir(parents=True, exist_ok=True)
        self._model.save_pretrained(out)
        self._tok.save_pretrained(out)
        (out / "router_meta.json").write_text(
            json.dumps(
                {
                    "router_type": self.router_type,
                    "model_name": self.model_name,
                    "max_length": self.max_length,
                    "n_classes": N_CLASSES,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path, device: str | None = None) -> BertRouter:
        src = Path(path)
        meta_path = src / "router_meta.json"
        model_name = "bert-base-uncased"
        max_length = 64
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            router_type = meta.get("router_type", "bert")
            if router_type != cls.router_type:
                raise ValueError(f"Expected router_type {cls.router_type!r}, got {router_type!r}")
            model_name = meta.get("model_name", model_name)
            max_length = int(meta.get("max_length", max_length))
        router = cls(model_name=model_name, max_length=max_length, device=device)
        router._setup(str(src))
        return router


def load_router(path: str | Path, device: str | None = None) -> QueryRouter:
    """Load a persisted router using type dispatch.

    - Directory with ``router_meta.json`` (or Hugging Face ``config.json``) -> ``BertRouter``
    - Joblib file with ``router_type == "tfidf"`` (or legacy dict without tag) -> ``TfidfLogRegRouter``
    """
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"Router path does not exist: {src}")
    if src.is_dir():
        meta_path = src / "router_meta.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            router_type = meta.get("router_type")
            if router_type == BertRouter.router_type:
                return BertRouter.load(src, device=device)
            raise ValueError(f"Unknown directory router_type {router_type!r} in {meta_path}")
        if (src / "config.json").is_file():
            return BertRouter.load(src, device=device)
        raise ValueError(f"Directory {src} is missing router_meta.json and config.json")
    blob = joblib.load(src)
    if not isinstance(blob, dict):
        raise ValueError(f"Expected dict router artifact in {src}")
    router_type = blob.get("router_type", TfidfLogRegRouter.router_type)
    if router_type == TfidfLogRegRouter.router_type:
        return TfidfLogRegRouter.load(src)
    raise ValueError(f"Unknown file router_type {router_type!r} in {src}")
