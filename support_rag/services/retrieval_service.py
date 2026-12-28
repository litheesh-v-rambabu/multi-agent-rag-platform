"""Retrieval microservice: hybrid search over the knowledge base.

    uvicorn support_rag.services.retrieval_service:app --port 8001
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from functools import lru_cache

from fastapi import FastAPI
from pydantic import BaseModel, Field

from ..config import get_settings
from ..retrieval import build_retriever
from .telemetry import instrument


@asynccontextmanager
async def lifespan(_app):
    if os.environ.get("WARMUP", "1") != "0":
        retriever()  # build indexes and models before taking traffic
    yield


app = FastAPI(title="support-rag retrieval service", lifespan=lifespan)
metrics = instrument(app)


@lru_cache(maxsize=1)
def retriever():
    return build_retriever(get_settings())


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    k: int = Field(default=3, ge=1, le=20)


@app.get("/health")
def health():
    r = retriever()
    return {"status": "ok", "service": "retrieval", "backend": r.backend, "chunks": len(r.chunks)}


@app.post("/search")
def search(req: SearchRequest):
    return {"hits": [h.to_dict() for h in retriever().search(req.query, req.k)]}


@app.get("/metrics")
def get_metrics():
    return metrics.snapshot()
