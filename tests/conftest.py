import warnings

import pytest

from support_rag.classifier.baseline import train_baseline
from support_rag.clients import LocalRetrieval, LocalTriage
from support_rag.config import Settings
from support_rag.retrieval import build_retriever

warnings.filterwarnings("ignore", category=FutureWarning)


@pytest.fixture(scope="session")
def settings():
    return Settings()


@pytest.fixture(scope="session")
def retriever(settings):
    return build_retriever(settings)


@pytest.fixture(scope="session")
def classifier():
    clf, _ = train_baseline()
    return clf


@pytest.fixture()
def graph(retriever, classifier):
    from support_rag.agents import SupportGraph

    return SupportGraph(LocalRetrieval(retriever), LocalTriage(classifier))
