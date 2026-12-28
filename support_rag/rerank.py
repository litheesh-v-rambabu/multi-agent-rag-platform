"""Re-rankers that rescore the fused candidate list. ``LexicalReranker`` is a fast feature-based
scorer; ``CrossEncoderReranker`` uses a Hugging Face cross-encoder when it is installed."""
from __future__ import annotations

from typing import Protocol

from .text import tokens


class Reranker(Protocol):
    name: str

    def score(self, query: str, texts: list[str], titles: list[str]) -> list[float]: ...


class LexicalReranker:
    """Scores each candidate by query-term coverage, title match, phrase (bigram) overlap and
    exact matches of code-like tokens (``AUTH-423``, ``429``)."""

    name = "lexical"

    def score(self, query, texts, titles):
        q = tokens(query)
        q_set = set(q)
        q_bigrams = set(zip(q, q[1:]))
        codes = {t for t in q_set if any(ch.isdigit() for ch in t)}
        out = []
        for text, title in zip(texts, titles):
            t = tokens(text)
            t_set = set(t)
            coverage = len(q_set & t_set) / max(1, len(q_set))
            title_hit = len(q_set & set(tokens(title))) / max(1, len(q_set))
            phrase = len(q_bigrams & set(zip(t, t[1:]))) / max(1, len(q_bigrams)) if q_bigrams else 0.0
            code_hit = len(codes & t_set) / len(codes) if codes else 0.0
            out.append(0.45 * coverage + 0.25 * title_hit + 0.15 * phrase + 0.15 * code_hit)
        return out


class CrossEncoderReranker:
    name = "cross-encoder"

    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder  # optional dependency

        self.model = CrossEncoder(model_name)

    def score(self, query, texts, titles):
        return [float(s) for s in self.model.predict([(query, t) for t in texts])]


def get_reranker(kind: str = "lexical", model_name: str = "") -> Reranker:
    if kind == "lexical":
        return LexicalReranker()
    if kind == "cross-encoder":
        return CrossEncoderReranker(model_name or "cross-encoder/ms-marco-MiniLM-L-6-v2")
    raise ValueError(f"unknown reranker {kind!r}")
