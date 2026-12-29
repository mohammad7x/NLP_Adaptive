import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.datasets import load_dataset_dir  # noqa: E402
from app.main import create_app  # noqa: E402


@pytest.fixture(scope="session")
def demo():
    return load_dataset_dir(ROOT / "data" / "demo")  # (corpus, queries, qrels)


@pytest.fixture()
def client(demo):
    corpus, _, _ = demo
    with TestClient(create_app(Settings(reranker_backend="lexical"))) as c:
        r = c.post("/documents", json={"documents": [{"id": d["id"], "title": d["title"], "text": d["text"]} for d in corpus]})
        assert r.status_code == 201
        yield c
