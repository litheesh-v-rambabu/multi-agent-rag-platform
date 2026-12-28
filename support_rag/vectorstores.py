"""Vector stores behind one interface: FAISS (default), Chroma, and a NumPy store for tests."""
from __future__ import annotations

import uuid
from typing import Protocol

import numpy as np


class VectorStore(Protocol):
    name: str

    def add(self, ids: list[str], vectors: np.ndarray) -> None: ...

    def search(self, vector: np.ndarray, k: int) -> list[tuple[str, float]]: ...


class NumpyStore:
    name = "numpy"

    def __init__(self, dim: int):
        self.ids: list[str] = []
        self.matrix = np.zeros((0, dim), dtype=np.float32)

    def add(self, ids, vectors):
        self.ids += list(ids)
        self.matrix = np.vstack([self.matrix, np.asarray(vectors, dtype=np.float32)])

    def search(self, vector, k):
        if not self.ids:
            return []
        scores = self.matrix @ np.asarray(vector, dtype=np.float32)
        order = np.argsort(-scores)[:k]
        return [(self.ids[i], float(scores[i])) for i in order]


class FaissStore:
    """Exact inner-product index; vectors are normalised, so scores are cosine similarities."""

    name = "faiss"

    def __init__(self, dim: int):
        import faiss

        self.index = faiss.IndexFlatIP(dim)
        self.ids: list[str] = []

    def add(self, ids, vectors):
        self.index.add(np.ascontiguousarray(vectors, dtype=np.float32))
        self.ids += list(ids)

    def search(self, vector, k):
        if not self.ids:
            return []
        scores, idx = self.index.search(np.asarray([vector], dtype=np.float32), min(k, len(self.ids)))
        return [(self.ids[i], float(s)) for s, i in zip(scores[0], idx[0]) if i >= 0]


class ChromaStore:
    """Chroma collection with cosine distance. In-memory by default; pass ``path`` to persist."""

    name = "chroma"

    def __init__(self, dim: int, path: str | None = None, collection: str | None = None):
        import chromadb

        client = chromadb.PersistentClient(path=path) if path else chromadb.EphemeralClient()
        self.collection = client.get_or_create_collection(
            collection or f"support-{uuid.uuid4().hex[:8]}", metadata={"hnsw:space": "cosine"}
        )
        self.dim = dim

    def add(self, ids, vectors):
        self.collection.add(ids=list(ids), embeddings=np.asarray(vectors, dtype=np.float32).tolist())

    def search(self, vector, k):
        count = self.collection.count()
        if not count:
            return []
        res = self.collection.query(query_embeddings=[np.asarray(vector).tolist()], n_results=min(k, count))
        return [(i, 1.0 - float(d)) for i, d in zip(res["ids"][0], res["distances"][0])]


def make_store(backend: str, dim: int) -> VectorStore:
    if backend == "faiss":
        return FaissStore(dim)
    if backend == "chroma":
        return ChromaStore(dim)
    if backend == "numpy":
        return NumpyStore(dim)
    raise ValueError(f"unknown vector backend {backend!r}")
