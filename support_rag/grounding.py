"""Groundedness: how much of an answer is supported by the passages it was built from.
Used by the verify agent at request time and by the offline judge in evaluation."""
from __future__ import annotations

import re

from .text import sentences, tokens

_CITE = re.compile(r"\[\d+\]")


def support(sentence: str, context_tokens: set[str]) -> float:
    toks = tokens(_CITE.sub("", sentence))
    return sum(t in context_tokens for t in toks) / len(toks) if toks else 1.0


def groundedness(answer: str, passages: list[str], threshold: float = 0.7) -> float:
    """Share of answer sentences whose content words mostly (``threshold``) occur in the passages."""
    claims = sentences(_CITE.sub("", answer)) or ([answer] if answer.strip() else [])
    if not claims:
        return 0.0
    ctx = set(tokens(" ".join(passages)))
    return sum(support(c, ctx) >= threshold for c in claims) / len(claims)
