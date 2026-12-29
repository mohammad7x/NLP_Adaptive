from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

StrategyName = Literal["auto", "bm25", "light", "heavy"]


class DocumentIn(BaseModel):
    id: str | None = Field(None, description="Optional id; an existing id is overwritten (upsert).")
    title: str = ""
    text: str = Field(min_length=1)


class DocumentsIn(BaseModel):
    documents: list[DocumentIn] = Field(min_length=1)
    replace: bool = Field(False, description="Clear the index before adding.")


class DocumentsOut(BaseModel):
    added: int
    total: int
    ids: list[str]


class SearchIn(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(10, ge=1, le=100)
    strategy: StrategyName = "auto"


class HitOut(BaseModel):
    rank: int
    doc_id: str
    title: str
    text: str
    score: float
    bm25_score: float


class RouteOut(BaseModel):
    strategy: str
    source: Literal["forced", "router", "default"]
    probabilities: dict[str, float] | None = None
    confidence: float | None = None
    escalated: bool = False


class SearchOut(BaseModel):
    query: str
    route: RouteOut
    hits: list[HitOut]
    timings_ms: dict[str, float]


class AskIn(SearchIn):
    top_k: int = Field(5, ge=1, le=20)


class AskOut(BaseModel):
    query: str
    answer: str
    generator: str
    route: RouteOut
    sources: list[HitOut]
    timings_ms: dict[str, float]


class RouteIn(BaseModel):
    query: str = Field(min_length=1)


class QueryIn(BaseModel):
    id: str
    text: str = Field(min_length=1)


class LabeledSetIn(BaseModel):
    queries: list[QueryIn] = Field(min_length=1)
    qrels: dict[str, dict[str, int]] = Field(description="query id -> {doc id: graded relevance}")
    lambda_cost: float | None = Field(None, ge=0.0, le=1.0, description="Latency weight; default from settings.")


class RouterFitIn(LabeledSetIn):
    test_size: float = Field(0.25, ge=0.0, le=0.5)
    seed: int = 0
    balance: Literal["downsample", "none"] = "downsample"
    save: bool = Field(False, description="Persist to ROUTER_PATH (if configured).")


class EvaluateIn(LabeledSetIn):
    pass
