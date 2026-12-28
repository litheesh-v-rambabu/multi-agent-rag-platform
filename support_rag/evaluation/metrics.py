"""Ranking metrics over lists of retrieved document ids."""
from __future__ import annotations


def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    top = retrieved[:k]
    return sum(d in relevant for d in top) / k if k else 0.0


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    return len(set(retrieved[:k]) & relevant) / len(relevant) if relevant else 0.0


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    for i, d in enumerate(retrieved, 1):
        if d in relevant:
            return 1.0 / i
    return 0.0


def summarize(runs: list[tuple[list[str], set[str]]], k: int = 3) -> dict[str, float]:
    n = max(1, len(runs))
    return {
        "precision@1": round(sum(precision_at_k(r, rel, 1) for r, rel in runs) / n, 4),
        f"precision@{k}": round(sum(precision_at_k(r, rel, k) for r, rel in runs) / n, 4),
        f"recall@{k}": round(sum(recall_at_k(r, rel, k) for r, rel in runs) / n, 4),
        "mrr": round(sum(reciprocal_rank(r, rel) for r, rel in runs) / n, 4),
    }
