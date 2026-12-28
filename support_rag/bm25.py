"""Okapi BM25 over chunk texts. Exact-term matching complements dense retrieval: error codes
such as ``SAML-403`` or ``UPLOAD-413`` are found even when the embedding misses them."""
from __future__ import annotations

import math
from collections import Counter

from .text import tokens


class BM25:
    def __init__(self, ids: list[str], texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.ids, self.k1, self.b = ids, k1, b
        self.docs = [Counter(tokens(t)) for t in texts]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = sum(self.lengths) / max(1, len(self.lengths))
        df = Counter(term for d in self.docs for term in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        q = tokens(query)
        out = []
        for doc, length in zip(self.docs, self.lengths):
            s = 0.0
            for term in q:
                tf = doc.get(term, 0)
                if tf:
                    norm = tf + self.k1 * (1 - self.b + self.b * length / self.avg_len)
                    s += self.idf[term] * tf * (self.k1 + 1) / norm
            out.append(s)
        return out

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        ranked = sorted(zip(self.ids, self.scores(query)), key=lambda x: -x[1])
        return [(i, s) for i, s in ranked[:k] if s > 0]
