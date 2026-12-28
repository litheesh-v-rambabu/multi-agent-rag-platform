"""Hybrid retrieval: dense vector search + BM25, fused with reciprocal rank fusion (RRF),
then re-ranked. ``TfidfBaseline`` is the single-signal baseline used in evaluation."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .bm25 import BM25
from .corpus import Chunk, chunk_corpus, load_corpus
from .embeddings import Embedder, get_embedder
from .rerank import Reranker, get_reranker
from .text import tokens
from .vectorstores import VectorStore, make_store


@dataclass
class Hit:
    chunk_id: str
    doc_id: str
    title: str
    category: str
    text: str
    score: float
    dense: float = 0.0
    bm25: float = 0.0
    rerank: float = 0.0
    relevance: float = 0.0  # absolute 0-1 match quality, used to decide whether to escalate

    def to_dict(self) -> dict:
        return asdict(self)


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], embedder: Embedder, store: VectorStore,
                 reranker: Reranker | None, candidates: int = 20, rrf_k: int = 60, rerank_weight: float = 0.7):
        self.chunks = {c.id: c for c in chunks}
        self.embedder, self.store, self.reranker = embedder, store, reranker
        self.candidates, self.rrf_k, self.rerank_weight = candidates, rrf_k, rerank_weight
        ids = [c.id for c in chunks]
        texts = [c.text for c in chunks]
        vectors = embedder.embed(texts)
        self.vectors = dict(zip(ids, vectors))
        self.store.add(ids, vectors)
        self.bm25 = BM25(ids, texts)

    @property
    def backend(self) -> str:
        return f"{self.store.name}+bm25+{self.reranker.name if self.reranker else 'none'}"

    def search(self, query: str, k: int = 3) -> list[Hit]:
        """Return the best chunk of each of the top ``k`` documents."""
        qv = self.embedder.embed([query])[0]
        dense = self.store.search(qv, self.candidates)
        sparse = self.bm25.search(query, self.candidates)
        fused: dict[str, float] = {}
        for ranking in (dense, sparse):
            for rank, (cid, _) in enumerate(ranking):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (self.rrf_k + rank + 1)
        if not fused:
            return []
        dense_s, sparse_s = dict(dense), dict(sparse)
        cids = sorted(fused, key=lambda c: -fused[c])[: self.candidates]
        fused_arr = np.array([fused[c] for c in cids])
        fused_norm = fused_arr / fused_arr.max()
        if self.reranker:
            rr = np.array(self.reranker.score(query, [self.chunks[c].text for c in cids],
                                              [self.chunks[c].title for c in cids]), dtype=float)
            span = rr.max() - rr.min()
            rr_norm = (rr - rr.min()) / span if span > 0 else np.ones_like(rr)
            final = self.rerank_weight * rr_norm + (1 - self.rerank_weight) * fused_norm
        else:
            rr = np.zeros(len(cids))
            final = fused_norm
        q_terms = set(tokens(query))
        hits: dict[str, Hit] = {}
        for i in np.argsort(-final):
            c = self.chunks[cids[i]]
            if c.doc_id in hits:
                continue
            cosine = float(np.dot(qv, self.vectors[c.id]))
            coverage = len(q_terms & set(tokens(c.text))) / max(1, len(q_terms))
            hits[c.doc_id] = Hit(c.id, c.doc_id, c.title, c.category, c.text, score=round(float(final[i]), 4),
                                 dense=round(float(dense_s.get(c.id, 0.0)), 4),
                                 bm25=round(float(sparse_s.get(c.id, 0.0)), 4),
                                 rerank=round(float(rr[i]), 4),
                                 relevance=round(0.5 * max(cosine, 0.0) + 0.5 * coverage, 4))
            if len(hits) == k:
                break
        return list(hits.values())


class TfidfBaseline:
    """Plain TF-IDF cosine search over whole articles with no fusion or re-ranking."""

    backend = "tfidf-baseline"

    def __init__(self, chunks: list[Chunk]):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = self.vectorizer.fit_transform([c.text for c in chunks])

    def search(self, query: str, k: int = 3) -> list[Hit]:
        sims = (self.matrix @ self.vectorizer.transform([query]).T).toarray().ravel()
        hits: dict[str, Hit] = {}
        for i in np.argsort(-sims):
            if sims[i] <= 0:
                break
            c = self.chunks[i]
            if c.doc_id not in hits:
                hits[c.doc_id] = Hit(c.id, c.doc_id, c.title, c.category, c.text, score=round(float(sims[i]), 4))
            if len(hits) == k:
                break
        return list(hits.values())


def build_retriever(settings=None) -> HybridRetriever:
    from .config import get_settings

    s = settings or get_settings()
    chunks = chunk_corpus(load_corpus(s.corpus_dir), s.chunk_words, s.chunk_overlap)
    embedder = get_embedder(s.embedder, s.embed_model)
    reranker = None if s.reranker == "none" else get_reranker(s.reranker, s.rerank_model)
    return HybridRetriever(chunks, embedder, make_store(s.vector_backend, embedder.dim), reranker,
                           candidates=s.candidates)
