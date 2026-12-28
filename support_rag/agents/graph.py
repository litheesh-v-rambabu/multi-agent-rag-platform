"""The support workflow as a LangGraph state graph.

    START -> extract --+
    START -> triage  --+-> retrieve --(relevant?)--> answer -> verify --(grounded?)--> END
                               |                                |
                               +--------- no ------> escalate <-+-- no
                                                        |
                                                       END

``extract`` and ``triage`` run in parallel; ``retrieve`` waits for both. Requests with nothing
relevant in the knowledge base, or whose draft answer is not grounded in the retrieved passages,
are handed to a human with the draft attached instead of being answered automatically."""
from __future__ import annotations

import operator
import time
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from ..grounding import groundedness
from ..llm import LocalExtractiveProvider, Provider
from .extraction import extract


class SupportState(TypedDict, total=False):
    query: str
    k: int
    extraction: dict
    triage: dict
    hits: list[dict]
    answer: str
    draft: str
    citations: list[dict]
    provider: str
    groundedness: float
    route: str
    needs_human: bool
    reasons: Annotated[list[str], operator.add]
    trace: Annotated[list[dict], operator.add]


def _timed(name: str, fn):
    def node(state: SupportState) -> dict:
        t0 = time.perf_counter()
        update = fn(state)
        update["trace"] = [{"node": name, "ms": round((time.perf_counter() - t0) * 1000, 2)}]
        return update
    return node


class SupportGraph:
    def __init__(self, retrieval, triage, provider: Provider | None = None,
                 min_relevance: float = 0.15, min_groundedness: float = 0.6, default_k: int = 3):
        self.retrieval, self.triage = retrieval, triage
        self.provider = provider or LocalExtractiveProvider()
        self.fallback = LocalExtractiveProvider()
        self.min_relevance, self.min_groundedness, self.default_k = min_relevance, min_groundedness, default_k
        self.graph = self._compile()

    # agents -------------------------------------------------------------------------------
    def _extract(self, state):
        return {"extraction": extract(state["query"])}

    def _triage(self, state):
        result = self.triage.classify(state["query"]).to_dict()
        reasons = []
        cues = extract(state["query"])["urgent_cues"]
        if cues and result["priority"] in ("normal", "low"):
            result["priority"], result["priority_rule"] = "high", f"raised by cue: {cues[0]}"
            reasons.append("urgency cue raised priority")
        return {"triage": result, "reasons": reasons}

    def _retrieve(self, state):
        hits = self.retrieval.search(state["query"], state.get("k") or self.default_k)
        return {"hits": [h.to_dict() for h in hits]}

    def _answer(self, state):
        passages = state["hits"]
        reasons = []
        try:
            gen = self.provider.generate(state["query"], passages)
        except Exception as exc:  # provider outage or open circuit: degrade, do not fail
            gen = self.fallback.generate(state["query"], passages)
            reasons.append(f"provider fallback: {type(exc).__name__}")
        cites = [{"n": n, "doc_id": passages[n - 1]["doc_id"], "title": passages[n - 1]["title"]}
                 for n in gen.citations if 0 < n <= len(passages)]
        return {"draft": gen.text, "provider": gen.provider, "citations": cites, "reasons": reasons}

    def _verify(self, state):
        score = groundedness(state["draft"], [h["text"] for h in state["hits"]])
        needs_human = state["triage"]["priority"] == "urgent"
        reasons = ["urgent ticket: agent notified"] if needs_human else []
        return {"groundedness": round(score, 3), "answer": state["draft"], "route": "auto_answer",
                "needs_human": needs_human, "reasons": reasons}

    def _escalate(self, state):
        hits = state.get("hits") or []
        if not hits or hits[0]["relevance"] < self.min_relevance:
            reason = "no relevant knowledge-base article"
        else:
            reason = f"draft not grounded (groundedness {state.get('groundedness', 0):.2f})"
        team = (state.get("triage") or {}).get("category", "general")
        return {"route": "human_handoff", "needs_human": True, "reasons": [reason],
                "answer": f"Thanks, we've passed this to the {team} support team and an agent will reply soon."}

    # routing ------------------------------------------------------------------------------
    def _after_retrieve(self, state) -> str:
        hits = state.get("hits") or []
        return "answer" if hits and hits[0]["relevance"] >= self.min_relevance else "escalate"

    def _after_answer(self, state) -> str:
        score = groundedness(state["draft"], [h["text"] for h in state["hits"]])
        return "verify" if score >= self.min_groundedness and state.get("citations") else "escalate"

    def _compile(self):
        g = StateGraph(SupportState)
        for name, fn in (("extract", self._extract), ("triage", self._triage), ("retrieve", self._retrieve),
                         ("answer", self._answer), ("verify", self._verify), ("escalate", self._escalate)):
            g.add_node(name, _timed(name, fn))
        g.add_edge(START, "extract")
        g.add_edge(START, "triage")
        g.add_edge(["extract", "triage"], "retrieve")
        g.add_conditional_edges("retrieve", self._after_retrieve, {"answer": "answer", "escalate": "escalate"})
        g.add_conditional_edges("answer", self._after_answer, {"verify": "verify", "escalate": "escalate"})
        g.add_edge("verify", END)
        g.add_edge("escalate", END)
        return g.compile()

    def run(self, query: str, k: int | None = None) -> dict[str, Any]:
        state = self.graph.invoke({"query": query, "k": k or self.default_k, "reasons": [], "trace": []})
        state.setdefault("groundedness", round(groundedness(state.get("draft", ""),
                                                            [h["text"] for h in state.get("hits", [])]), 3)
                         if state.get("draft") else 0.0)
        return dict(state)


def build_graph(settings=None, retrieval=None, triage=None, provider=None) -> SupportGraph:
    from ..clients import HttpRetrieval, HttpTriage, LocalRetrieval, LocalTriage
    from ..config import get_settings
    from ..llm import get_provider

    s = settings or get_settings()
    if retrieval is None:
        if s.retrieval_url:
            retrieval = HttpRetrieval(s.retrieval_url, timeout=s.http_timeout)
        else:
            from ..retrieval import build_retriever

            retrieval = LocalRetrieval(build_retriever(s))
    if triage is None:
        if s.triage_url:
            triage = HttpTriage(s.triage_url, timeout=s.http_timeout)
        else:
            from ..classifier import get_classifier

            triage = LocalTriage(get_classifier(s.classifier_adapter_dir))
    return SupportGraph(retrieval, triage, provider or get_provider(s), min_relevance=s.min_retrieval_score,
                        min_groundedness=s.min_groundedness, default_k=s.top_k)
