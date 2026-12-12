import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.retrieval import RetrievedChunk, get_retriever

HIT = RetrievedChunk(chunk_id="leave_policy-002", text="Employees receive 12 days...",
                     source="leave_policy.md", title="Leave Policy",
                     section="Sick Leave", score=0.81)


class FakeRetriever:
    """Satisfies the Retriever protocol; records what it was called with."""
    def __init__(self, results):
        self.results = results
        self.calls = []

    def retrieve(self, query, sources=None, top_k=None):
        self.calls.append((query, sources, top_k))
        return self.results


@pytest.fixture
def fake():
    return FakeRetriever([HIT])


@pytest.fixture
def client(fake):
    app.dependency_overrides[get_retriever] = lambda: fake
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_search_returns_hits_with_citation(client):
    resp = client.post("/search", json={"question": "sick leave?"})
    assert resp.status_code == 200
    hit = resp.json()["hits"][0]
    assert hit["citation"] == "leave_policy.md › Sick Leave"
    assert hit["score"] == 0.81


def test_search_passes_filters_and_top_k(client, fake):
    client.post("/search", json={"question": "  leave?  ", "top_k": 2,
                                 "sources": ["leave_policy.md"]})
    assert fake.calls == [("leave?", ["leave_policy.md"], 2)]


def test_empty_results_are_valid(client, fake):
    fake.results = []
    resp = client.post("/search", json={"question": "capital of France?"})
    assert resp.status_code == 200
    assert resp.json()["hits"] == []


@pytest.mark.parametrize("payload", [{"question": "   "}, {"question": "x", "top_k": 0},
                                     {"question": "x", "top_k": 21}])
def test_invalid_search_requests_return_422(client, payload):
    assert client.post("/search", json=payload).status_code == 422