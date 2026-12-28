# Architecture

## Request flow

```mermaid
flowchart LR
    client[Client / MCP client] --> gw[Gateway service\nFastAPI :8000]
    gw -->|LangGraph| graph
    subgraph graph[Agent graph]
        direction LR
        ex[Extraction agent] --> rt[Retrieval agent]
        tr[Triage agent] --> rt
        rt -->|relevant| an[Answer agent]
        rt -->|nothing relevant| esc[Escalate to human]
        an --> vf[Verify agent]
        an -->|not grounded| esc
    end
    tr -.HTTP, retry + breaker.-> ts[Triage service\nFastAPI :8002\nQLoRA or TF-IDF LR]
    rt -.HTTP, retry + breaker.-> rs[Retrieval service\nFastAPI :8001\nFAISS / Chroma + BM25 + re-rank]
    an -.retry + breaker.-> llm[(LLM provider\nOpenAI-compatible)]
    an -->|provider down| local[Local extractive answerer]
```

## Agents

| Agent | Input | Output | Notes |
|---|---|---|---|
| Extraction | ticket text | emails, error codes, invoice, order and transaction ids, products, urgency cues | regex, no model call |
| Triage | ticket text | category, priority, confidences | classifier service; an explicit urgency cue raises `normal`/`low` to `high` |
| Retrieval | question | top-k passages with dense, BM25, re-rank and relevance scores | one passage per article |
| Answer | question + passages | cited draft | hosted LLM with fallback to the local extractive answerer |
| Verify | draft + passages | groundedness score | urgent tickets are answered and also flagged for a human |
| Escalate | state | handoff message, reason | used when nothing relevant is found or the draft is not grounded |

Extraction and triage run in parallel; retrieval waits for both (LangGraph join edge).

## Retrieval

1. Articles are split into ~90-word chunks along paragraph boundaries with a 20-word overlap; the
   article title is prefixed to each chunk.
2. Dense search (FAISS `IndexFlatIP` or a Chroma cosine collection) and BM25 each return 20
   candidates.
3. Reciprocal rank fusion (k = 60) merges the two lists.
4. The re-ranker (feature-based by default, cross-encoder optional) rescores the fused list;
   the final score is 0.7 x re-rank + 0.3 x fused rank.
5. The best chunk of each article is kept, so the top-k are k different articles.

`relevance` on each hit is an absolute score (half dense cosine, half query-term coverage)
that the graph compares with `MIN_RETRIEVAL_SCORE` to decide whether to escalate.

## Resilience

* Every HTTP call between services and to the LLM provider goes through `retry` (exponential
  backoff 0.1 s, 0.2 s, ... with +/-10% jitter, capped) inside a per-dependency `CircuitBreaker`.
* A breaker opens after N consecutive failures, fails fast while open (the gateway returns
  `503`), and lets one trial call through after the recovery timeout.
* An LLM outage does not fail requests: the answer agent falls back to the local extractive
  answerer and records `provider fallback` in `reasons`.

## Evaluation and CI

`support_rag.evaluation.run_eval` measures retrieval (P@1, P@k, Recall@k, MRR) for the TF-IDF
baseline and the hybrid retriever on both vector backends, triage accuracy on held-out ticket
templates, and answer faithfulness and relevance with an LLM-as-judge (offline heuristic judge
when no API key is configured). CI fails when any metric falls below `eval/thresholds.json`.
