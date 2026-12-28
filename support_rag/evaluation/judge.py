"""LLM-as-judge for generated answers.

``LLMJudge`` asks a model to grade each answer for faithfulness to the retrieved passages and
relevance to the question, returning strict JSON. ``HeuristicJudge`` gives the same output
offline (token support for faithfulness, query-term coverage for relevance) so CI can run the
judge stage without an API key. Both return scores in [0, 1]."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

import httpx

from ..grounding import groundedness
from ..resilience import CircuitBreaker, retry
from ..text import tokens

RUBRIC = """You grade answers from a customer-support assistant.
Score two things from 0 to 1:
- faithfulness: every claim in the ANSWER is supported by the PASSAGES (1 = fully supported, 0 = invented).
- relevance: the ANSWER addresses the QUESTION (1 = directly answers it, 0 = unrelated).
Reply with JSON only: {"faithfulness": <float>, "relevance": <float>, "reason": "<one sentence>"}"""


@dataclass
class Verdict:
    faithfulness: float
    relevance: float
    reason: str
    judge: str


class HeuristicJudge:
    name = "heuristic"

    def grade(self, question: str, answer: str, passages: list[str]) -> Verdict:
        q = set(tokens(question))
        a = set(tokens(answer))
        relevance = len(q & a) / max(1, len(q))
        return Verdict(round(groundedness(answer, passages), 3), round(min(1.0, relevance * 1.5), 3),
                       "token-support heuristic", self.name)


class LLMJudge:
    name = "llm"

    def __init__(self, base_url: str, api_key: str, model: str, client: httpx.Client | None = None, sleep=None):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.client = client or httpx.Client(timeout=30, headers={"Authorization": f"Bearer {api_key}"})
        self.breaker = CircuitBreaker("judge", failure_threshold=3, recovery_timeout=30)
        self.sleep = sleep

    def _ask(self, question, answer, passages) -> dict:
        ctx = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages, 1))
        body = {"model": self.model, "temperature": 0, "response_format": {"type": "json_object"},
                "messages": [{"role": "system", "content": RUBRIC},
                             {"role": "user", "content": f"QUESTION: {question}\n\nPASSAGES:\n{ctx}\n\nANSWER: {answer}"}]}
        resp = self.client.post(self.url, json=body)
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        match = re.search(r"\{.*\}", content, re.S)
        return json.loads(match.group(0) if match else content)

    def grade(self, question, answer, passages) -> Verdict:
        kwargs = {"sleep": self.sleep} if self.sleep else {}
        data = retry(lambda: self.breaker.call(self._ask, question, answer, passages), attempts=3,
                     retry_on=(httpx.HTTPError, json.JSONDecodeError, KeyError), **kwargs)
        clamp = lambda x: max(0.0, min(1.0, float(x)))  # noqa: E731
        return Verdict(clamp(data["faithfulness"]), clamp(data["relevance"]), str(data.get("reason", "")), self.name)


def get_judge(settings) -> HeuristicJudge | LLMJudge:
    if settings.llm_provider == "openai" and settings.openai_api_key:
        return LLMJudge(settings.openai_base_url, settings.openai_api_key, settings.openai_model)
    return HeuristicJudge()
