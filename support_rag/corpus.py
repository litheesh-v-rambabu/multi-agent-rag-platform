"""Load knowledge-base articles and split them into overlapping chunks."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    category: str
    text: str


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    title: str
    category: str
    text: str


_FRONT = re.compile(r"^---\n(.*?)\n---\n", re.S)


def parse_article(doc_id: str, raw: str) -> Document:
    meta: dict[str, str] = {}
    m = _FRONT.match(raw)
    if m:
        for line in m.group(1).splitlines():
            if ":" in line:
                key, value = line.split(":", 1)
                meta[key.strip()] = value.strip()
        raw = raw[m.end():]
    lines = raw.strip().splitlines()
    title = lines[0].lstrip("# ").strip() if lines else doc_id
    body = "\n".join(lines[1:]).strip()
    return Document(id=doc_id, title=title, category=meta.get("category", "general"), text=body)


def load_corpus(directory: str | Path) -> list[Document]:
    docs = [parse_article(p.stem, p.read_text(encoding="utf-8")) for p in sorted(Path(directory).glob("*.md"))]
    if not docs:
        raise FileNotFoundError(f"no .md articles in {directory}")
    return docs


def chunk_document(doc: Document, max_words: int = 90, overlap: int = 20) -> list[Chunk]:
    """Pack whole paragraphs into chunks of about ``max_words`` words; carry the last
    ``overlap`` words into the next chunk so a fact split across a boundary is still found.
    The title is prefixed to every chunk so each chunk stands on its own."""
    if overlap >= max_words:
        raise ValueError("overlap must be smaller than max_words")
    pieces: list[list[str]] = []
    for para in re.split(r"\n\s*\n", doc.text):
        words = para.split()
        step = max_words - overlap
        while len(words) > max_words:  # split one very long paragraph into windows
            pieces.append(words[:max_words])
            words = words[step:]
        if words:
            pieces.append(words)
    chunks: list[list[str]] = []
    current: list[str] = []
    for words in pieces:
        if current and len(current) + len(words) > max_words:
            chunks.append(current)
            current = current[-overlap:]
        current = current + words
    if current:
        chunks.append(current)
    return [
        Chunk(id=f"{doc.id}#{i}", doc_id=doc.id, title=doc.title, category=doc.category,
              text=f"{doc.title}. " + " ".join(words))
        for i, words in enumerate(chunks)
    ]


def chunk_corpus(docs: list[Document], max_words: int = 90, overlap: int = 20) -> list[Chunk]:
    return [c for d in docs for c in chunk_document(d, max_words, overlap)]
