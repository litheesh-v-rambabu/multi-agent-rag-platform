from support_rag.classifier.data import generate_tickets, train_test_split


def test_split_holds_out_whole_templates():
    train, test = train_test_split(generate_tickets())
    assert not {t["template"] for t in train} & {t["template"] for t in test}
    assert {t["category"] for t in test} == {"billing", "account", "technical", "general"}


def test_classifier_generalises_to_unseen_phrasings(classifier):
    _, test = train_test_split(generate_tickets())
    metrics = classifier.evaluate(test)
    assert metrics["category_accuracy"] >= 0.75
    assert metrics["priority_accuracy"] >= 0.45  # four classes, chance is 0.25


def test_prediction_has_confidences(classifier):
    r = classifier.predict("I was charged twice and need a refund for the duplicate payment")
    assert r.category == "billing" and 0 < r.category_confidence <= 1 and r.model == "tfidf-logreg"


def test_qlora_module_imports_without_gpu_libraries():
    from support_rag.classifier import qlora

    assert len(qlora.LABELS) == 16 and "billing|urgent" in qlora.LABELS
    assert {"q_proj", "v_proj"} <= set(qlora.LORA_TARGETS)


def test_loader_falls_back_to_baseline_without_adapter(tmp_path):
    from support_rag.classifier import get_classifier

    assert get_classifier(str(tmp_path)).name == "tfidf-logreg"
