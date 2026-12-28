import numpy as np
import pytest

from support_rag.bm25 import BM25
from support_rag.embeddings import HashingEmbedder
from support_rag.evaluation.dataset import EVAL_SET
from support_rag.evaluation.metrics import summarize
from support_rag.vectorstores import make_store


def test_hashing_embedder_is_normalised_and_deterministic():
    e = HashingEmbedder()
    a, b = e.embed(["refund my invoice", "refund my invoice"])
    assert np.allclose(a, b) and abs(np.linalg.norm(a) - 1) < 1e-5
    sims = e.embed(["refunds for invoices"]) @ e.embed(["refund invoice", "webhook signature"]).T
    assert sims[0, 0] > sims[0, 1]


@pytest.mark.parametrize("backend", ["numpy", "faiss", "chroma"])
def test_vector_backends_agree(backend):
    rng = np.random.default_rng(0)
    vecs = rng.normal(size=(20, 16)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    store = make_store(backend, 16)
    store.add([f"id{i}" for i in range(20)], vecs)
    top = store.search(vecs[7], 3)
    assert top[0][0] == "id7" and top[0][1] == pytest.approx(1.0, abs=1e-4)


def test_bm25_matches_exact_error_code():
    bm = BM25(["a", "b"], ["upload failed with UPLOAD-413 payload too large", "password reset link"])
    assert bm.search("UPLOAD-413", 2)[0][0] == "a"


def test_error_codes_retrieve_the_right_article(retriever):
    for q, doc in [("SAML-410", "support_04"), ("AUTH-423", "support_20"), ("INT-401 token revoked", "support_23")]:
        assert retriever.search(q, 3)[0].doc_id == doc


def test_one_hit_per_document_with_scores(retriever):
    hits = retriever.search("how do I reset my password", 3)
    assert len({h.doc_id for h in hits}) == len(hits) == 3
    assert hits[0].doc_id == "support_01" and 0 < hits[0].relevance <= 1


def test_hybrid_beats_single_signal_baseline(retriever, settings):
    from support_rag.corpus import chunk_corpus, load_corpus
    from support_rag.retrieval import TfidfBaseline

    baseline = TfidfBaseline(chunk_corpus(load_corpus(settings.corpus_dir)))

    def score(s):
        return summarize([([h.doc_id for h in s.search(i["q"], 3)], set(i["relevant"])) for i in EVAL_SET])

    hybrid, base = score(retriever), score(baseline)
    assert hybrid["mrr"] >= base["mrr"]
    assert hybrid["precision@1"] >= 0.85


def test_out_of_scope_queries_have_low_relevance(retriever):
    assert retriever.search("recipe for chocolate cake", 1)[0].relevance < 0.15
