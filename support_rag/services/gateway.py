"""Gateway: the public REST API. Runs the LangGraph agent workflow and calls the retrieval and
triage services over HTTP when RETRIEVAL_URL / TRIAGE_URL are set (in-process otherwise).

    uvicorn support_rag.services.gateway:app --port 8000
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ..agents import SupportGraph, build_graph
from ..resilience import CircuitOpenError
from .telemetry import instrument


@asynccontextmanager
async def lifespan(_app):
    if os.environ.get("WARMUP", "1") != "0":
        current_graph()  # build indexes and models before taking traffic
    yield


app = FastAPI(title="Multi-Agent RAG Platform for Support Operations", version="2.0.0", lifespan=lifespan)
metrics = instrument(app)


_graph: SupportGraph | None = None


def set_graph(g: SupportGraph | None) -> None:
    """Swap the workflow (used by tests and when embedding the gateway in another app)."""
    global _graph
    _graph = g


def current_graph() -> SupportGraph:
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


class AskRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    k: int = Field(default=3, ge=1, le=10)


class TextRequest(BaseModel):
    text: str = Field(min_length=1, max_length=8000)


@app.get("/health")
def health():
    return {"status": "ok", "service": "gateway"}


@app.post("/v1/ask")
def ask(req: AskRequest):
    try:
        out = current_graph().run(req.query, req.k)
    except CircuitOpenError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    metrics.routes[out.get("route", "unknown")] += 1
    keys = ("answer", "route", "needs_human", "reasons", "triage", "extraction", "citations", "groundedness",
            "provider", "hits", "trace")
    return {k: out.get(k) for k in keys}


@app.post("/v1/triage")
def triage(req: TextRequest):
    g = current_graph()
    try:
        return g.triage.classify(req.text).to_dict()
    except CircuitOpenError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/v1/search")
def search(req: AskRequest):
    try:
        return {"hits": [h.to_dict() for h in current_graph().retrieval.search(req.query, req.k)]}
    except CircuitOpenError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/metrics")
def get_metrics():
    snap = metrics.snapshot()
    g = current_graph()
    snap["circuits"] = [b.breaker.snapshot() for b in (g.retrieval, g.triage) if hasattr(b, "breaker")]
    return snap
