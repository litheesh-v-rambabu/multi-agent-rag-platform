"""TF-IDF (word + character n-grams) and logistic regression, one model per label.
It trains in about a second on CPU and is the fallback when no QLoRA adapter is available."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from .data import load_tickets, train_test_split


@dataclass
class TriageResult:
    category: str
    priority: str
    category_confidence: float
    priority_confidence: float
    model: str

    def to_dict(self) -> dict:
        return asdict(self)


def _pipeline() -> Pipeline:
    features = FeatureUnion([
        ("words", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
        ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
    ])
    return Pipeline([("features", features), ("clf", LogisticRegression(max_iter=2000))])


class BaselineTriageClassifier:
    name = "tfidf-logreg"

    def __init__(self):
        self.models = {"category": _pipeline(), "priority": _pipeline()}

    def fit(self, tickets: list[dict]) -> BaselineTriageClassifier:
        texts = [t["text"] for t in tickets]
        for label, model in self.models.items():
            model.fit(texts, [t[label] for t in tickets])
        return self

    def _predict(self, label: str, text: str) -> tuple[str, float]:
        model = self.models[label]
        probs = model.predict_proba([text])[0]
        i = int(np.argmax(probs))
        return str(model.classes_[i]), float(probs[i])

    def predict(self, text: str) -> TriageResult:
        cat, cat_p = self._predict("category", text)
        pri, pri_p = self._predict("priority", text)
        return TriageResult(cat, pri, round(cat_p, 4), round(pri_p, 4), self.name)

    def evaluate(self, tickets: list[dict]) -> dict[str, float]:
        texts = [t["text"] for t in tickets]
        return {f"{label}_accuracy": round(float(np.mean(model.predict(texts) == np.array([t[label] for t in tickets]))), 4)
                for label, model in self.models.items()}


def train_baseline(path: str | None = None) -> tuple[BaselineTriageClassifier, dict[str, float]]:
    train, test = train_test_split(load_tickets(path))
    clf = BaselineTriageClassifier().fit(train)
    return clf, clf.evaluate(test)
