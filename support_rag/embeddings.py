"""Embedders. ``HashingEmbedder`` is dependency-free and deterministic, so tests and CI run
offline; ``SentenceTransformerEmbedder`` is the production choice."""
from __future__ import annotations

import hashlib
from typing import Protocol

import numpy as np

from .text import tokens


class Embedder(Protocol):
    dim: int
    name: str

    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    """Signed feature hashing over stemmed words, word bigrams and character 4-grams.
    Character n-grams give some robustness to paraphrase and typos; the vectors are
    L2-normalised so inner product equals cosine similarity."""

    name = "hashing"

    def __init__(self, dim: int = 4096):
        self.dim = dim

    def _features(self, text: str) -> list[tuple[str, float]]:
        toks = tokens(text)
        feats = [(f"w:{t}", 1.0) for t in toks]
        feats += [(f"b:{a}_{b}", 0.7) for a, b in zip(toks, toks[1:])]
        for t in toks:
            padded = f"<{t}>"
            feats += [(f"c:{padded[i:i + 4]}", 0.3) for i in range(max(1, len(padded) - 3))]
        return feats

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for feat, weight in self._features(text):
                h = int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=8).digest(), "little")
                out[row, h % self.dim] += weight if (h >> 63) & 1 else -weight
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


class SentenceTransformerEmbedder:
    name = "sentence-transformers"

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # optional dependency

        self.model = SentenceTransformer(model_name)
        self.dim = int(self.model.get_sentence_embedding_dimension())

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype=np.float32)


def get_embedder(kind: str = "hashing", model_name: str = "") -> Embedder:
    if kind == "hashing":
        return HashingEmbedder()
    if kind == "sentence-transformers":
        return SentenceTransformerEmbedder(model_name or "sentence-transformers/all-MiniLM-L6-v2")
    raise ValueError(f"unknown embedder {kind!r}")
