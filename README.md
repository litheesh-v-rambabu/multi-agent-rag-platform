# Multi-Agent RAG Platform for Support Operations

A microservice platform that answers and triages customer-support tickets. A LangGraph workflow
coordinates triage, extraction, retrieval, answer and verification agents over a hybrid
retrieval pipeline (FAISS or Chroma dense search, BM25, rank fusion and re-ranking). Answers are
cited and checked for groundedness, and anything the knowledge base can't support goes to a human.
It ships as three FastAPI services in Docker, a REST API, and an MCP server, with retries,
circuit breakers, and a CI evaluation gate that uses LLM-as-judge scoring.

Everything runs offline by default (no API keys), so the full test suite and the evaluation
gate run in CI. Production settings swap in sentence-transformer embeddings, a cross-encoder
re-ranker, a QLoRA fine-tuned triage model and a hosted LLM through environment variables.

## Architecture

```mermaid
flowchart LR
    client[REST client / MCP client] --> gw[Gateway :8000]
    gw --> ex[Extraction agent]
    gw --> tr[Triage agent]
    ex --> rt[Retrieval agent]
    tr --> rt
    rt -->|relevant| an[Answer agent]
    rt -->|nothing relevant| esc[Human handoff]
    an -->|grounded| vf[Verify agent]
    an -->|not grounded| esc
    tr -.HTTP + retry + breaker.-> ts[Triage service :8002]
    rt -.HTTP + retry + breaker.-> rs[Retrieval service :8001]
    an -.retry + breaker.-> llm[(LLM provider)]
```

| Component | What it does | Code |
|---|---|---|
| Agent graph | LangGraph `StateGraph`; extraction and triage run in parallel, then retrieval, answer, verify, with conditional routing to a human handoff | `support_rag/agents/graph.py` |
| Hybrid retrieval | paragraph chunking with overlap, FAISS or Chroma dense search plus BM25, reciprocal rank fusion, re-ranking, one passage per article | `support_rag/retrieval.py` |
| Re-ranking | feature-based re-ranker by default; Hugging Face cross-encoder with `RERANKER=cross-encoder` | `support_rag/rerank.py` |
| Triage classifier | QLoRA fine-tuning (4-bit NF4 + LoRA, PEFT) of a small open-weight LLM; TF-IDF + logistic regression CPU fallback | `support_rag/classifier/` |
| LLM layer | OpenAI-compatible chat provider with retries and a circuit breaker; local extractive answerer for offline use and as the outage fallback | `support_rag/llm.py` |
| Resilience | circuit breaker (closed, open, half-open) and exponential backoff with jitter on every network call | `support_rag/resilience.py` |
| Services | gateway, retrieval and triage FastAPI apps with health and metrics (p50/p95/p99 latency, error rate, breaker state) | `support_rag/services/` |
| MCP server | `search_knowledge_base`, `triage_ticket`, `answer_question` tools over stdio or streamable HTTP | `support_rag/mcp_server.py` |
| Evaluation | precision@k, recall@k, MRR, triage accuracy, LLM-as-judge faithfulness and relevance, CI gate | `support_rag/evaluation/` |

More detail is in [docs/architecture.md](docs/architecture.md).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

make test     # 42 offline tests
make eval     # evaluation report in reports/, fails if below eval/thresholds.json
make serve    # gateway on http://localhost:8000 (in-process retrieval and triage)
```

```bash
curl -s localhost:8000/v1/ask -H 'content-type: application/json' \
  -d '{"query": "URGENT: SSO fails with SAML-403 for all users, reach me at ana@acme.io"}'
```

The response holds the cited `answer`, the `route` (`auto_answer` or `human_handoff`),
`needs_human`, `triage`, extracted fields, `citations`, `groundedness`, the retrieved `hits` with
their dense, BM25, re-rank and relevance scores, and a per-agent `trace` with timings.

### Run as microservices

```bash
docker compose up --build   # retrieval :8001, triage :8002, gateway :8000
```

The gateway calls the other two services over HTTP whenever `RETRIEVAL_URL` and `TRIAGE_URL`
are set. Each dependency has its own circuit breaker; while one is open the gateway answers
`503` at once instead of waiting on timeouts. `GET /metrics` on any service shows request counts,
latency percentiles and breaker states.

### MCP server

```bash
python -m support_rag.mcp_server                 # stdio
python -m support_rag.mcp_server --http --port 8010
```

Example client configuration:

```json
{"mcpServers": {"support-rag": {"command": "python", "args": ["-m", "support_rag.mcp_server"],
                                "cwd": "/path/to/multi-agent-rag-platform"}}}
```

### Use a hosted LLM

```bash
export LLM_PROVIDER=openai OPENAI_API_KEY=... OPENAI_MODEL=gpt-4o-mini
# any OpenAI-compatible endpoint works, e.g. vLLM or Ollama:
export OPENAI_BASE_URL=http://localhost:11434/v1
```

With a key set, the evaluation also switches from the heuristic judge to the LLM judge.

### Fine-tune the triage classifier with QLoRA (GPU)

```bash
pip install -r requirements-gpu.txt
python -m support_rag.classifier.qlora --output artifacts/triage-qlora --epochs 3
export CLASSIFIER_ADAPTER_DIR=artifacts/triage-qlora   # the triage service now loads the adapter
```

The script loads `Qwen/Qwen2.5-0.5B` in 4-bit NF4, trains rank-16 LoRA adapters on the
attention and MLP projections with a sequence-classification head over the 16 category and
priority pairs, and saves only the adapter. Without an adapter the service uses the CPU baseline.

## Evaluation

Measured by `make eval` on the 30-article sample knowledge base in `corpus/`, with 42 labelled
questions (about half paraphrased so they share few words with the article) and 5 questions the
knowledge base can't answer. Default offline settings: hashing embedder, feature-based
re-ranker, local extractive answers, heuristic judge.

| Retriever | P@1 | P@3 | Recall@3 | MRR |
|---|---|---|---|---|
| TF-IDF baseline | 0.833 | 0.302 | 0.881 | 0.865 |
| Hybrid, FAISS | 0.881 | 0.302 | 0.869 | 0.881 |
| Hybrid, Chroma | 0.881 | 0.302 | 0.869 | 0.881 |
| Hybrid, FAISS, no re-ranking | 0.857 | 0.302 | 0.869 | 0.869 |

Most questions have one relevant article, so P@3 is capped near 0.33.

* Triage baseline on ticket phrasings held out from training: category accuracy 0.821,
  priority accuracy 0.586 (four classes).
* Answers: 92.9% answered automatically; 4 of the 5 out-of-scope questions were handed to a
  human. The local answerer only quotes retrieved passages, so its faithfulness of 1.0 holds by
  construction; the judge matters when a hosted LLM writes the answers.
* In-process workflow latency: p50 8.0 ms, p95 9.3 ms.

The paraphrased questions are where the offline hashing embedder is weakest; set
`EMBEDDER=sentence-transformers` and `RERANKER=cross-encoder` (`pip install -r requirements-ml.txt`)
to run the same evaluation with real embeddings. CI uploads the report as an artifact and fails
the build if any metric drops below `eval/thresholds.json`.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `VECTOR_BACKEND` | `faiss` | `faiss`, `chroma` or `numpy` |
| `EMBEDDER` | `hashing` | `hashing` (offline) or `sentence-transformers` |
| `EMBED_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | embedding model |
| `RERANKER` | `lexical` | `lexical`, `cross-encoder` or `none` |
| `TOP_K` / `CANDIDATES` | `3` / `20` | passages returned / candidates per retriever before fusion |
| `CHUNK_WORDS` / `CHUNK_OVERLAP` | `90` / `20` | chunk size and overlap in words |
| `MIN_RETRIEVAL_SCORE` | `0.15` | below this the request goes to a human |
| `MIN_GROUNDEDNESS` | `0.6` | drafts below this go to a human |
| `LLM_PROVIDER` | `local` | `local` or `openai` (any OpenAI-compatible endpoint) |
| `CLASSIFIER_ADAPTER_DIR` | | QLoRA adapter directory for the triage service |
| `RETRIEVAL_URL` / `TRIAGE_URL` | | call these services over HTTP instead of in-process |
| `CORPUS_DIR` | `corpus/` | Markdown articles with `category` front matter |

## Project layout

```
support_rag/
  agents/          LangGraph workflow and the extraction agent
  classifier/      ticket data, TF-IDF baseline, QLoRA trainer and loader
  evaluation/      labelled questions, metrics, LLM-as-judge, report and CI gate
  services/        gateway, retrieval and triage FastAPI services, telemetry
  retrieval.py     hybrid retriever and TF-IDF baseline
  vectorstores.py  FAISS, Chroma and NumPy stores
  bm25.py rerank.py embeddings.py corpus.py llm.py resilience.py grounding.py mcp_server.py
corpus/            sample knowledge base (synthetic)
eval/              CI thresholds
tests/             offline pytest suite
app.py             Streamlit front end (pip install -r requirements-app.txt)
```

## License

MIT
