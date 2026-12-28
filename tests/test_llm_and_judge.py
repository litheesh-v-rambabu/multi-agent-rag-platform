import json

import httpx
import pytest

from support_rag.evaluation.judge import HeuristicJudge, LLMJudge
from support_rag.grounding import groundedness
from support_rag.llm import LocalExtractiveProvider, OpenAICompatibleProvider, RetryableProviderError, build_prompt
from support_rag.resilience import CircuitBreaker, CircuitOpenError

PASSAGES = [{"title": "Refund policy", "relevance": 0.5,
             "text": "Annual plans can be refunded in full within 14 days of purchase. Refunds go to the original card."}]


def chat_reply(content):
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def test_prompt_numbers_passages_and_states_grounding_rules():
    prompt = build_prompt("refund?", PASSAGES)
    assert "[1] Refund policy" in prompt and prompt.endswith("Answer with citations:")


def test_local_provider_cites_passages():
    gen = LocalExtractiveProvider().generate("Can annual plans be refunded?", PASSAGES)
    assert gen.citations == [1] and "14 days" in gen.text


def test_openai_provider_retries_5xx_then_succeeds():
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(503) if len(seen) == 1 else chat_reply("Within 14 days [1].")

    p = OpenAICompatibleProvider("http://llm/v1", "k", "m", client=httpx.Client(transport=httpx.MockTransport(handler)),
                                 sleep=lambda s: None)
    gen = p.generate("refund?", PASSAGES)
    assert gen.text == "Within 14 days [1]." and gen.citations == [1] and len(seen) == 2
    assert seen[0]["messages"][0]["role"] == "system"


def test_openai_provider_opens_circuit_after_repeated_failures():
    breaker = CircuitBreaker("llm", failure_threshold=3, recovery_timeout=60)
    p = OpenAICompatibleProvider("http://llm/v1", "k", "m", breaker=breaker, sleep=lambda s: None,
                                 client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500))))
    with pytest.raises(RetryableProviderError):
        p.generate("q", PASSAGES)
    assert breaker.state == "open"
    with pytest.raises(CircuitOpenError):
        p.generate("q", PASSAGES)


def test_groundedness_separates_supported_and_invented_claims():
    ctx = [p["text"] for p in PASSAGES]
    assert groundedness("Annual plans can be refunded within 14 days of purchase [1].", ctx) == 1.0
    assert groundedness("Refunds are paid in gold coins by carrier pigeon.", ctx) == 0.0


def test_heuristic_judge():
    v = HeuristicJudge().grade("Can annual plans be refunded?", "Annual plans can be refunded in full within 14 days.",
                               [PASSAGES[0]["text"]])
    assert v.faithfulness == 1.0 and v.relevance > 0.5


def test_llm_judge_parses_json_verdict():
    verdict = json.dumps({"faithfulness": 0.9, "relevance": 1.2, "reason": "supported"})
    j = LLMJudge("http://llm/v1", "k", "m", sleep=lambda s: None,
                 client=httpx.Client(transport=httpx.MockTransport(lambda r: chat_reply("Sure: " + verdict))))
    v = j.grade("q", "a", ["p"])
    assert (v.faithfulness, v.relevance, v.judge) == (0.9, 1.0, "llm")
