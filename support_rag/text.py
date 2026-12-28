"""Tokenization shared by BM25, the hashing embedder, the re-ranker and the judge."""
from __future__ import annotations

import re

_WORD = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*")
STOPWORDS = frozenset(
    "a an the and or but if of to in on at for from by with without is are was were be been being "
    "it its this that these those i me my we our you your he she they them their do does did can "
    "could should would will just how what when where why which who whom not no so than too very "
    "there here into out up down over about after before again also any all some each".split()
)


def stem(word: str) -> str:
    """A deliberately small suffix stripper: enough to match 'invoices'/'invoice' and
    'charged'/'charge' without pulling in a stemming library."""
    for suffix in ("ations", "ation", "ings", "ing", "ies", "ed", "es", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            word = word[: -len(suffix)] + ("y" if suffix == "ies" else "")
            break
    if len(word) > 4 and word.endswith("e"):
        word = word[:-1]  # charge/charged -> charg, invoice/invoices -> invoic
    return word


def tokens(text: str, drop_stopwords: bool = True) -> list[str]:
    out = []
    for w in _WORD.findall(text.lower()):
        if len(w) < 2 or (drop_stopwords and w in STOPWORDS):
            continue
        out.append(stem(w))
    return out


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if len(p.strip().split()) >= 3]
