from __future__ import annotations

import os
from dataclasses import dataclass


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    return value if value not in (None, "") else default


@dataclass(frozen=True)
class Settings:
    # "lexical": dependency-light stand-ins (works anywhere, used for tests/demo).
    # "cross-encoder": the models used in the paper (needs requirements-models.txt).
    reranker_backend: str = "lexical"
    light_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    heavy_model: str = "BAAI/bge-reranker-v2-m3"
    device: str | None = None
    reranker_batch_size: int = 50
    reranker_max_length: int = 512
    reranker_fp16: bool = False

    top_k_retrieve: int = 50  # BM25 candidates handed to the rerankers (paper: 50)
    lambda_cost: float = 0.05  # latency weight in the utility (paper: 0.05)

    # Used by strategy="auto" when no router has been trained/loaded yet.
    default_strategy: str = "light"
    # Optional extension (paper's "future work"): if the router's top probability is
    # below this value, escalate to the heavy reranker. 0 disables it.
    min_confidence: float = 0.0

    router_path: str | None = None
    corpus_path: str | None = None

    # Optional OpenAI-compatible chat endpoint for answer generation.
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    llm_model: str = "gpt-4o-mini"
    llm_timeout: float = 60.0


def load_settings() -> Settings:
    """Build settings from environment variables (all optional)."""
    return Settings(
        reranker_backend=_env("RERANKER_BACKEND", "lexical") or "lexical",
        light_model=_env("LIGHT_MODEL", Settings.light_model) or Settings.light_model,
        heavy_model=_env("HEAVY_MODEL", Settings.heavy_model) or Settings.heavy_model,
        device=_env("DEVICE"),
        reranker_batch_size=int(_env("RERANKER_BATCH_SIZE", "50") or 50),
        reranker_max_length=int(_env("RERANKER_MAX_LENGTH", "512") or 512),
        reranker_fp16=(_env("RERANKER_FP16", "0") or "0").lower() in {"1", "true", "yes"},
        top_k_retrieve=int(_env("TOP_K_RETRIEVE", "50") or 50),
        lambda_cost=float(_env("LAMBDA_COST", "0.05") or 0.05),
        default_strategy=_env("DEFAULT_STRATEGY", "light") or "light",
        min_confidence=float(_env("MIN_CONFIDENCE", "0") or 0.0),
        router_path=_env("ROUTER_PATH"),
        corpus_path=_env("CORPUS_PATH"),
        llm_base_url=_env("LLM_BASE_URL"),
        llm_api_key=_env("LLM_API_KEY"),
        llm_model=_env("LLM_MODEL", "gpt-4o-mini") or "gpt-4o-mini",
        llm_timeout=float(_env("LLM_TIMEOUT", "60") or 60.0),
    )
