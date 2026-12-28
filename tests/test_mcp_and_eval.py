import asyncio
import json

from support_rag import mcp_server
from support_rag.agents import SupportGraph
from support_rag.clients import LocalRetrieval, LocalTriage
from support_rag.evaluation.metrics import precision_at_k, recall_at_k, reciprocal_rank, summarize
from support_rag.evaluation.run_eval import check_gate


def test_mcp_server_lists_and_calls_tools(retriever, classifier, monkeypatch):
    g = SupportGraph(LocalRetrieval(retriever), LocalTriage(classifier))
    monkeypatch.setattr(mcp_server, "_graph", lambda: g)
    tools = {t.name for t in asyncio.run(mcp_server.server.list_tools())}
    assert tools == {"search_knowledge_base", "triage_ticket", "answer_question"}
    res = asyncio.run(mcp_server.server.call_tool("answer_question", {"question": "How do I reset my password?"}))
    assert not res.is_error
    assert json.loads(res.content[0].text)["route"] == "auto_answer"
    res = asyncio.run(mcp_server.server.call_tool("triage_ticket", {"text": "contact me at bo@x.io about a refund"}))
    data = json.loads(res.content[0].text)
    assert data["extraction"]["emails"] == ["bo@x.io"]


def test_ranking_metrics():
    assert precision_at_k(["a", "b", "c"], {"a", "c"}, 3) == 2 / 3
    assert recall_at_k(["a", "b"], {"a", "z"}, 2) == 0.5
    assert reciprocal_rank(["x", "a"], {"a"}) == 0.5
    assert summarize([(["a"], {"a"}), (["b"], {"a"})], k=1)["precision@1"] == 0.5


def test_eval_gate_reports_each_failing_metric():
    report = {"retrieval": {"hybrid_faiss": {"mrr": 0.9}}, "answers": {"faithfulness": 0.5}}
    assert check_gate(report, {"retrieval.hybrid_faiss.mrr": 0.8}) == []
    assert check_gate(report, {"answers.faithfulness": 0.8}) == ["answers.faithfulness = 0.5 < 0.8"]
