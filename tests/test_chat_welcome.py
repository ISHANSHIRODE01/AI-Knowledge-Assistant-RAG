import json

import pytest
from fastapi.testclient import TestClient

from backend.app import main
from backend.app.api.query import quick_reply


@pytest.mark.parametrize("message", ["hi", "hiii", "Hellooo!", "Heyyy there", "What can I ask?"])
def test_welcome_works_without_an_index_or_provider(message):
    client = TestClient(main.app)
    answer = client.post("/api/v1/query", json={"question": message}).json()
    assert "Welcome to the AI Knowledge Assistant" in answer["answer"]
    assert not answer["abstained"] and answer["citations"] == []
    response = client.post("/api/v1/stream", json={"question": message})
    event = json.loads(response.text.removeprefix("data: "))
    assert response.status_code == 200 and event["is_final"]
    assert event["final"] == answer["answer"]


@pytest.mark.parametrize("message", ["Hi, what is BM25?", "What can you answer about BERT?", "What is HI in retrieval?", "How does ML compare with rule-based methods?", "hiii, how does RAGAS measure faithfulness?"])
def test_research_questions_do_not_match_welcome(message):
    assert quick_reply(message) is None


@pytest.mark.parametrize("message", ["what is ML", "What's machine learning?", "ML?", "hiii, what does ML stand for?"])
def test_general_question_redirect_works_without_an_index_or_provider(message, monkeypatch):
    from backend.app.api import query

    def no_retrieval():
        pytest.fail("A general question redirect must not call the RAG pipeline")

    monkeypatch.setattr(query, "get_rag_pipeline", no_retrieval)
    client = TestClient(main.app)
    result = client.post("/api/v1/query", json={"question": message})
    assert result.status_code == 200
    reply = result.json()
    assert all(text in reply["answer"] for text in ("arXiv abstracts", "ACL Anthology papers", "BERT", "RAGAS"))
    assert reply["citations"] == [] and reply["abstained"]
    stream = client.post("/api/v1/stream", json={"question": message})
    frame = json.loads(stream.text.removeprefix("data: "))
    assert frame["final"] == reply["answer"] and frame["is_final"] and frame["abstained"]
