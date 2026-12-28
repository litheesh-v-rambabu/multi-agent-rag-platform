"""MCP server exposing the platform as tools for MCP clients (desktop assistants, IDE agents).

    python -m support_rag.mcp_server                    # stdio
    python -m support_rag.mcp_server --http --port 8010 # streamable HTTP
"""
from __future__ import annotations

import argparse
from functools import lru_cache

from mcp.server import MCPServer

from .agents import SupportGraph, build_graph

server = MCPServer("support-rag", instructions="Search the support knowledge base, triage tickets and draft "
                                                "grounded answers with citations.")


@lru_cache(maxsize=1)
def _graph() -> SupportGraph:
    return build_graph()


@server.tool()
def search_knowledge_base(query: str, k: int = 3) -> list[dict]:
    """Hybrid search (dense + BM25 + re-ranking) over the support knowledge base."""
    return [{"doc_id": h.doc_id, "title": h.title, "text": h.text, "score": h.score, "relevance": h.relevance}
            for h in _graph().retrieval.search(query, max(1, min(k, 10)))]


@server.tool()
def triage_ticket(text: str) -> dict:
    """Classify a support ticket into a category and priority, and extract structured fields."""
    from .agents.extraction import extract

    return {"triage": _graph().triage.classify(text).to_dict(), "extraction": extract(text)}


@server.tool()
def answer_question(question: str) -> dict:
    """Run the full multi-agent workflow and return a cited answer or a human handoff."""
    out = _graph().run(question)
    return {k: out.get(k) for k in ("answer", "route", "needs_human", "reasons", "citations", "groundedness")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--http", action="store_true", help="serve streamable HTTP instead of stdio")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8010)
    a = ap.parse_args()
    if a.http:
        server.run("streamable-http", host=a.host, port=a.port)
    else:
        server.run("stdio")


if __name__ == "__main__":
    main()
