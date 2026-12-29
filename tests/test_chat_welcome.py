import json

import pytest
from fastapi.testclient import TestClient

from backend.app import main
from backend.app.api.query import welcome_reply


@pytest.mark.parametrize("message", ["hi", "Hello!", "Hey there", "What can I ask?"])
def test_welcome_works_without_an_index_or_provider(message):
    client = TestClient(main.app)
    answer = client.post("/api/v1/query", json={"question": message}).json()
    assert "Welcome to the AI Knowledge Assistant" in answer["answer"]
    assert not answer["abstained"] and answer["citations"] == []
    response = client.post("/api/v1/stream", json={"question": message})
    event = json.loads(response.text.removeprefix("data: "))
    assert response.status_code == 200 and event["is_final"]
    assert event["final"] == answer["answer"]


@pytest.mark.parametrize("message", ["Hi, what is BM25?", "What can you answer about BERT?", "What is HI in retrieval?"])
def test_research_questions_do_not_match_welcome(message):
    assert welcome_reply(message) is None
