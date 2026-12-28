"""How agents reach the retrieval and triage capabilities: in-process, or over HTTP to the
retrieval and triage microservices with a timeout, retries with exponential backoff and a
circuit breaker per dependency."""
from __future__ import annotations

from typing import Protocol

import httpx

from .classifier import TriageResult
from .resilience import CircuitBreaker, retry
from .retrieval import Hit


class RetrievalBackend(Protocol):
    def search(self, query: str, k: int) -> list[Hit]: ...


class TriageBackend(Protocol):
    def classify(self, text: str) -> TriageResult: ...


class LocalRetrieval:
    def __init__(self, retriever):
        self.retriever = retriever

    def search(self, query, k):
        return self.retriever.search(query, k)


class LocalTriage:
    def __init__(self, classifier):
        self.classifier = classifier

    def classify(self, text):
        return self.classifier.predict(text)


class _HttpBackend:
    def __init__(self, base_url: str, name: str, client: httpx.Client | None = None, timeout: float = 5.0,
                 breaker: CircuitBreaker | None = None, attempts: int = 3, sleep=None):
        self.base_url = base_url.rstrip("/")
        self.client = client or httpx.Client(timeout=timeout)
        self.breaker = breaker or CircuitBreaker(name, failure_threshold=5, recovery_timeout=15)
        self.attempts = attempts
        self.sleep = sleep

    def _post(self, path: str, payload: dict) -> dict:
        def once():
            resp = self.client.post(self.base_url + path, json=payload)
            resp.raise_for_status()
            return resp.json()

        kwargs = {"sleep": self.sleep} if self.sleep else {}
        return retry(lambda: self.breaker.call(once), attempts=self.attempts, base=0.1,
                     retry_on=(httpx.HTTPError,), **kwargs)


class HttpRetrieval(_HttpBackend):
    def __init__(self, base_url: str, **kw):
        super().__init__(base_url, "retrieval-service", **kw)

    def search(self, query, k):
        data = self._post("/search", {"query": query, "k": k})
        return [Hit(**h) for h in data["hits"]]


class HttpTriage(_HttpBackend):
    def __init__(self, base_url: str, **kw):
        super().__init__(base_url, "triage-service", **kw)

    def classify(self, text):
        return TriageResult(**self._post("/classify", {"text": text}))
