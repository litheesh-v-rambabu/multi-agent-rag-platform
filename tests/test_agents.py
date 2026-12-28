from support_rag.agents.extraction import extract
from support_rag.llm import Generation


def test_extraction_pulls_structured_fields():
    out = extract("URGENT: invoice INV-20931 failed, txn_9fA82kLm, contact ana@acme.io. API gives HTTP 429 and SAML-403")
    assert out["emails"] == ["ana@acme.io"]
    assert out["invoice_ids"] == ["INV-20931"]
    assert out["transaction_ids"] == ["txn_9fA82kLm"]
    assert {"SAML-403", "HTTP 429"} <= set(out["error_codes"])
    assert "api" in out["products"] and "urgent" in out["urgent_cues"]


def test_answerable_question_is_answered_with_citations(graph):
    out = graph.run("How do I reset my password?")
    assert out["route"] == "auto_answer" and not out["needs_human"]
    assert out["citations"][0]["doc_id"] == "support_01"
    assert "[1]" in out["answer"] and out["groundedness"] >= 0.6
    # extract and triage run in parallel, then retrieve, answer, verify
    nodes = [t["node"] for t in out["trace"]]
    assert set(nodes[:2]) == {"extract", "triage"} and nodes[2:] == ["retrieve", "answer", "verify"]


def test_out_of_scope_question_goes_to_a_human(graph):
    out = graph.run("Recommend a recipe for chocolate cake")
    assert out["route"] == "human_handoff" and out["needs_human"]
    assert "no relevant knowledge-base article" in out["reasons"]
    assert [t["node"] for t in out["trace"]][-1] == "escalate"


def test_urgent_ticket_is_answered_and_flagged(graph):
    out = graph.run("URGENT: production is down for all 300 users, SSO fails with SAML-403 audience mismatch")
    assert out["triage"]["priority"] in ("urgent", "high")
    assert out["needs_human"]
    assert out["citations"][0]["doc_id"] == "support_04"


class Hallucinator:
    name = "hallucinator"

    def generate(self, question, passages):
        return Generation("Our refunds are paid in gold coins delivered by carrier pigeon [1].", self.name, [1])


class Broken:
    name = "broken"

    def generate(self, question, passages):
        raise ConnectionError("provider down")


def test_ungrounded_draft_is_escalated(retriever, classifier):
    from support_rag.agents import SupportGraph
    from support_rag.clients import LocalRetrieval, LocalTriage

    g = SupportGraph(LocalRetrieval(retriever), LocalTriage(classifier), provider=Hallucinator())
    out = g.run("What is the refund policy for annual plans?")
    assert out["route"] == "human_handoff"
    assert any("not grounded" in r for r in out["reasons"])
    assert "gold coins" in out["draft"] and "gold coins" not in out["answer"]


def test_provider_outage_falls_back_to_local(retriever, classifier):
    from support_rag.agents import SupportGraph
    from support_rag.clients import LocalRetrieval, LocalTriage

    out = SupportGraph(LocalRetrieval(retriever), LocalTriage(classifier), provider=Broken()).run(
        "How do I reset my password?")
    assert out["route"] == "auto_answer" and out["provider"] == "local-extractive"
    assert "provider fallback: ConnectionError" in out["reasons"]
