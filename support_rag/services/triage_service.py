"""Triage microservice: category and priority for a ticket (QLoRA adapter or CPU baseline).

    uvicorn support_rag.services.triage_service:app --port 8002
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel, Field

from ..classifier import get_classifier
from ..config import get_settings
from .telemetry import instrument


@asynccontextmanager
async def lifespan(_app):
    if os.environ.get("WARMUP", "1") != "0":
        classifier()  # build indexes and models before taking traffic
    yield


app = FastAPI(title="support-rag triage service", lifespan=lifespan)
metrics = instrument(app)


def classifier():
    return get_classifier(get_settings().classifier_adapter_dir)


class ClassifyRequest(BaseModel):
    text: str = Field(min_length=1, max_length=8000)


@app.get("/health")
def health():
    return {"status": "ok", "service": "triage", "model": classifier().name}


@app.post("/classify")
def classify(req: ClassifyRequest):
    return classifier().predict(req.text).to_dict()


@app.get("/metrics")
def get_metrics():
    return metrics.snapshot()
