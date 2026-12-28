"""Runtime settings, read from environment variables so every service can be configured in Docker."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default).strip()


@dataclass(frozen=True)
class Settings:
    corpus_dir: Path = field(default_factory=lambda: Path(_env("CORPUS_DIR", str(ROOT / "corpus"))))
    # retrieval
    vector_backend: str = field(default_factory=lambda: _env("VECTOR_BACKEND", "faiss"))  # faiss | chroma | numpy
    embedder: str = field(default_factory=lambda: _env("EMBEDDER", "hashing"))  # hashing | sentence-transformers
    embed_model: str = field(default_factory=lambda: _env("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
    reranker: str = field(default_factory=lambda: _env("RERANKER", "lexical"))  # lexical | cross-encoder
    rerank_model: str = field(default_factory=lambda: _env("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"))
    chunk_words: int = field(default_factory=lambda: int(_env("CHUNK_WORDS", "90")))
    chunk_overlap: int = field(default_factory=lambda: int(_env("CHUNK_OVERLAP", "20")))
    top_k: int = field(default_factory=lambda: int(_env("TOP_K", "3")))
    candidates: int = field(default_factory=lambda: int(_env("CANDIDATES", "20")))
    min_retrieval_score: float = field(default_factory=lambda: float(_env("MIN_RETRIEVAL_SCORE", "0.15")))
    # generation
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "local"))  # local | openai
    openai_base_url: str = field(default_factory=lambda: _env("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    openai_model: str = field(default_factory=lambda: _env("OPENAI_MODEL", "gpt-4o-mini"))
    openai_api_key: str = field(default_factory=lambda: _env("OPENAI_API_KEY", ""))
    min_groundedness: float = field(default_factory=lambda: float(_env("MIN_GROUNDEDNESS", "0.6")))
    # triage classifier
    classifier_adapter_dir: str = field(default_factory=lambda: _env("CLASSIFIER_ADAPTER_DIR", ""))
    # microservices: when set, the gateway calls these over HTTP instead of in-process
    retrieval_url: str = field(default_factory=lambda: _env("RETRIEVAL_URL", ""))
    triage_url: str = field(default_factory=lambda: _env("TRIAGE_URL", ""))
    http_timeout: float = field(default_factory=lambda: float(_env("HTTP_TIMEOUT", "5")))


def get_settings() -> Settings:
    return Settings()
