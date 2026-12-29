"""Loaders for JSONL corpora and BEIR-format datasets."""

from __future__ import annotations

import csv
import json
from pathlib import Path


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_corpus(path: str | Path) -> list[dict]:
    """Rows with ``_id`` (or ``id``), optional ``title`` and ``text`` (BEIR corpus.jsonl style)."""
    docs = []
    for row in read_jsonl(path):
        doc_id = row.get("_id", row.get("id"))
        docs.append({"id": None if doc_id is None else str(doc_id), "title": row.get("title", "") or "", "text": row["text"]})
    return docs


def load_queries(path: str | Path) -> dict[str, str]:
    return {str(r.get("_id", r.get("id"))): r["text"] for r in read_jsonl(path)}


def load_qrels(path: str | Path) -> dict[str, dict[str, int]]:
    """TSV ``query-id<TAB>corpus-id<TAB>score`` (a header row is skipped automatically)."""
    qrels: dict[str, dict[str, int]] = {}
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.reader(f, delimiter="\t"):
            if len(row) < 3 or not row[2].strip().lstrip("-").isdigit():
                continue
            qrels.setdefault(row[0], {})[row[1]] = int(row[2])
    return qrels


def load_dataset_dir(directory: str | Path, qrels_file: str | None = None):
    """Load ``corpus.jsonl`` + ``queries.jsonl`` + qrels from a folder.

    Works for the demo folder (``qrels.tsv``) and for an unzipped BEIR dataset
    (``qrels/test.tsv``).
    """
    d = Path(directory)
    if qrels_file:
        qrels_path = d / qrels_file
    else:
        qrels_path = d / "qrels.tsv" if (d / "qrels.tsv").exists() else d / "qrels" / "test.tsv"
    return load_corpus(d / "corpus.jsonl"), load_queries(d / "queries.jsonl"), load_qrels(qrels_path)
