import httpx
import pytest
from fastapi.testclient import TestClient

from support_rag.agents import SupportGraph
from support_rag.clients import HttpRetrieval, HttpTriage, LocalRetrieval, LocalTriage
from support_rag.resilience import CircuitBreaker
from support_rag.services import gateway, retrieval_service, triage_service


@pytest.fixture()
def local_gateway(retriever, classifier):
    gateway.set_graph(SupportGraph(LocalRetrieval(retriever), LocalTriage(classifier)))
    yield TestClient(gateway.app)
    gateway.set_graph(None)


def test_gateway_ask_triage_search_and_metrics(local_gateway):
    c = local_gateway
    assert c.get("/health").json()["status"] == "ok"
    r = c.post("/v1/ask", json={"query": "API returns 429 Too Many Requests"}).json()
    assert r["route"] == "auto_answer" and r["citations"][0]["doc_id"] == "support_05"
    assert c.post("/v1/triage", json={"text": "refund my duplicate charge"}).json()["category"] == "billing"
    assert len(c.post("/v1/search", json={"query": "webhook signature", "k": 2}).json()["hits"]) == 2
    assert c.post("/v1/ask", json={"query": ""}).status_code == 422
    m = c.get("/metrics").json()
    assert m["requests"]["/v1/ask"] == 2 and m["routes"]["auto_answer"] == 1 and m["latency_ms"]["p95"] > 0


def test_microservices_over_http(retriever, classifier, monkeypatch):
    """Gateway -> retrieval and triage services over HTTP (in-memory transport)."""
    monkeypatch.setattr(retrieval_service, "retriever", lambda: retriever)
    monkeypatch.setattr(triage_service, "classifier", lambda: classifier)
    r_client = TestClient(retrieval_service.app)
    t_client = TestClient(triage_service.app)
    graph = SupportGraph(HttpRetrieval("http://testserver", client=r_client),
                         HttpTriage("http://testserver", client=t_client))
    out = graph.run("How do I enable two-factor authentication?")
    assert out["route"] == "auto_answer" and out["citations"][0]["doc_id"] == "support_07"
    assert r_client.get("/health").json()["backend"] == retriever.backend
    assert t_client.get("/health").json()["model"] == "tfidf-logreg"


def test_retrieval_outage_trips_breaker_and_gateway_returns_503(classifier):
    calls = []

    def down(request):
        calls.append(1)
        return httpx.Response(503)

    breaker = CircuitBreaker("retrieval-service", failure_threshold=3, recovery_timeout=60)
    retrieval = HttpRetrieval("http://retrieval", client=httpx.Client(transport=httpx.MockTransport(down)),
                              breaker=breaker, sleep=lambda s: None)
    gateway.set_graph(SupportGraph(retrieval, LocalTriage(classifier)))
    try:
        c = TestClient(gateway.app, raise_server_exceptions=False)
        first = c.post("/v1/ask", json={"query": "reset password"})
        assert first.status_code == 500 and len(calls) == 3  # three attempts with backoff
        assert breaker.state == "open"
        second = c.post("/v1/ask", json={"query": "reset password"})
        assert second.status_code == 503 and len(calls) == 3  # failed fast, dependency not called
        assert c.get("/metrics").json()["circuits"][0]["state"] == "open"
    finally:
        gateway.set_graph(None)
