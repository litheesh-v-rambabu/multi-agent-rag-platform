"""Evaluate the platform and optionally gate CI on the results.

    python -m support_rag.evaluation.run_eval --out reports --gate eval/thresholds.json

Measures, on the sample corpus and labelled questions in this repo:
  * retrieval: TF-IDF baseline vs hybrid (dense + BM25 + RRF + re-ranking), per vector backend
  * triage: classifier accuracy on held-out ticket templates
  * answers: LLM-as-judge faithfulness and relevance, handoff rate on out-of-scope questions
  * latency of the full agent workflow (p50 / p95, in-process)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..agents import build_graph
from ..classifier.baseline import train_baseline
from ..clients import LocalRetrieval, LocalTriage
from ..config import get_settings
from ..corpus import chunk_corpus, load_corpus
from ..retrieval import TfidfBaseline, build_retriever
from .dataset import EVAL_SET, OUT_OF_SCOPE
from .judge import get_judge
from .metrics import summarize


def eval_retrieval(searcher, k: int) -> dict:
    runs = [([h.doc_id for h in searcher.search(item["q"], k)], set(item["relevant"])) for item in EVAL_SET]
    return summarize(runs, k)


def run(k: int = 3, backends: tuple[str, ...] = ("faiss", "chroma")) -> dict:
    settings = get_settings()
    chunks = chunk_corpus(load_corpus(settings.corpus_dir), settings.chunk_words, settings.chunk_overlap)
    report: dict = {"questions": len(EVAL_SET), "out_of_scope_questions": len(OUT_OF_SCOPE), "k": k,
                    "embedder": settings.embedder, "reranker": settings.reranker, "retrieval": {}}
    report["retrieval"]["tfidf_baseline"] = eval_retrieval(TfidfBaseline(chunks), k)
    retriever = None
    for backend in backends:
        r = build_retriever(replace(settings, vector_backend=backend))
        report["retrieval"][f"hybrid_{backend}"] = eval_retrieval(r, k)
        retriever = retriever or r
    report["retrieval"]["hybrid_no_rerank"] = eval_retrieval(build_retriever(replace(settings, reranker="none")), k)

    clf, triage_metrics = train_baseline()
    report["triage"] = {"model": clf.name, **triage_metrics}

    graph = build_graph(settings, retrieval=LocalRetrieval(retriever), triage=LocalTriage(clf))
    judge = get_judge(settings)
    verdicts, latencies, answered = [], [], 0
    for item in EVAL_SET:
        t0 = time.perf_counter()
        out = graph.run(item["q"], k)
        latencies.append((time.perf_counter() - t0) * 1000)
        if out["route"] == "auto_answer":
            answered += 1
            v = judge.grade(item["q"], out["answer"], [h["text"] for h in out["hits"]])
            verdicts.append(v)
    handed_off = sum(graph.run(q, k)["route"] == "human_handoff" for q in OUT_OF_SCOPE)
    report["answers"] = {
        "judge": judge.name,
        "auto_answer_rate": round(answered / len(EVAL_SET), 4),
        "faithfulness": round(float(np.mean([v.faithfulness for v in verdicts])), 4) if verdicts else 0.0,
        "relevance": round(float(np.mean([v.relevance for v in verdicts])), 4) if verdicts else 0.0,
        "out_of_scope_handoff_rate": round(handed_off / len(OUT_OF_SCOPE), 4),
    }
    report["latency_ms"] = {"p50": round(float(np.percentile(latencies, 50)), 2),
                            "p95": round(float(np.percentile(latencies, 95)), 2)}
    return report


def _get(report: dict, dotted: str):
    cur = report
    for part in dotted.split("."):
        cur = cur[part]
    return cur


def check_gate(report: dict, thresholds: dict) -> list[str]:
    """Return a failure message for every metric below its minimum."""
    return [f"{name} = {_get(report, name)} < {minimum}" for name, minimum in thresholds.items()
            if _get(report, name) < minimum]


def to_markdown(report: dict) -> str:
    k = report["k"]
    lines = ["# Evaluation report", "",
             f"{report['questions']} labelled questions, {report['out_of_scope_questions']} out-of-scope questions, "
             f"embedder `{report['embedder']}`, re-ranker `{report['reranker']}`.", "",
             f"| Retriever | P@1 | P@{k} | Recall@{k} | MRR |", "|---|---|---|---|---|"]
    for name, m in report["retrieval"].items():
        lines.append(f"| {name} | {m['precision@1']:.3f} | {m[f'precision@{k}']:.3f} | {m[f'recall@{k}']:.3f} | {m['mrr']:.3f} |")
    t, a, lat = report["triage"], report["answers"], report["latency_ms"]
    lines += ["", f"Triage ({t['model']}, unseen templates): category accuracy {t['category_accuracy']:.3f}, "
                  f"priority accuracy {t['priority_accuracy']:.3f}.", "",
              f"Answers ({a['judge']} judge): auto-answer rate {a['auto_answer_rate']:.3f}, faithfulness "
              f"{a['faithfulness']:.3f}, relevance {a['relevance']:.3f}, out-of-scope handoff rate "
              f"{a['out_of_scope_handoff_rate']:.3f}.", "",
              f"Workflow latency (in-process): p50 {lat['p50']:.1f} ms, p95 {lat['p95']:.1f} ms.", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--out", default="reports")
    ap.add_argument("--gate", help="JSON file of minimum values, e.g. {\"retrieval.hybrid_faiss.mrr\": 0.7}")
    a = ap.parse_args(argv)
    report = run(a.k)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval.json").write_text(json.dumps(report, indent=2))
    (out / "eval.md").write_text(to_markdown(report))
    print(to_markdown(report))
    if a.gate:
        failures = check_gate(report, json.loads(Path(a.gate).read_text()))
        if failures:
            print("EVAL GATE FAILED:\n  " + "\n  ".join(failures), file=sys.stderr)
            return 1
        print("eval gate passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
