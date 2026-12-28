"""In-process request metrics exposed on /metrics: counts, error rate and latency percentiles."""
from __future__ import annotations

import threading
import time
from collections import Counter, deque

import numpy as np
from fastapi import FastAPI, Request


class Metrics:
    def __init__(self, window: int = 2000):
        self.lock = threading.Lock()
        self.latencies: deque[float] = deque(maxlen=window)
        self.requests = Counter()
        self.errors = Counter()
        self.routes = Counter()
        self.started = time.time()

    def record(self, path: str, ms: float, status: int) -> None:
        with self.lock:
            self.requests[path] += 1
            if status >= 500:
                self.errors[path] += 1
            self.latencies.append(ms)

    def snapshot(self) -> dict:
        with self.lock:
            lat = np.array(self.latencies) if self.latencies else np.array([0.0])
            total = sum(self.requests.values())
            return {
                "uptime_s": round(time.time() - self.started, 1),
                "requests": dict(self.requests),
                "errors": dict(self.errors),
                "error_rate": round(sum(self.errors.values()) / total, 4) if total else 0.0,
                "latency_ms": {"p50": round(float(np.percentile(lat, 50)), 2),
                               "p95": round(float(np.percentile(lat, 95)), 2),
                               "p99": round(float(np.percentile(lat, 99)), 2)},
                "routes": dict(self.routes),
            }


def instrument(app: FastAPI) -> Metrics:
    metrics = Metrics()

    @app.middleware("http")
    async def _timing(request: Request, call_next):
        t0 = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            if request.url.path not in ("/metrics", "/health"):
                metrics.record(request.url.path, (time.perf_counter() - t0) * 1000, status)

    return metrics
