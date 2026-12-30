import json

from fastapi.testclient import TestClient

from backend.app import main
from backend.app.api import query
from backend.app.core.constants import QA_PROMPT_TEMPLATE
from backend.app.rag.pipeline import RAGPipeline


def test_explanatory_paragraphs_keep_citations_in_json_and_stream(monkeypatch):
    identifier = "P-123456789abc"
    snippet = "Faithfulness is the number of supported statements divided by the total."
    paragraphs = [
        f"Faithfulness is the fraction of claims supported by the context. [{identifier}]",
        f"Check each extracted statement against the evidence, then divide the supported count by the total. [{identifier}]",
        f"**Illustrative example:** If four of five statements are supported, the score is 0.8. [{identifier}]",
    ]
    draft = "\n".join([*paragraphs, "An unsupported claim. [P-000000000000]"])

    class Generator:
        def generate_response(self, *args):
            return draft

        async def generate_response_stream(self, *args):
            for offset in range(0, len(draft), 11):
                yield draft[offset:offset + 11]

        def verify_claims(self, _):
            return json.dumps({"supported": [
                {"claim": n, "evidence": [{"id": identifier, "quote": snippet}]}
                for n in range(1, 4)
            ]})

    pipeline = object.__new__(RAGPipeline)
    pipeline.generator = Generator()
    pipeline._prepare_context = lambda *args: {identifier: {
        "id": identifier, "title": "RAGAS", "source": "acl:2024.eacl-demo.16", "snippet": snippet,
    }}
    monkeypatch.setattr(query, "get_rag_pipeline", lambda: pipeline)
    client = TestClient(main.app)
    body = {"question": "How does the score work?"}
    result = client.post("/api/v1/query", json=body).json()
    frames = [
        json.loads(line[6:])
        for line in client.post("/api/v1/stream", json=body).text.splitlines()
        if line.startswith("data: ")
    ]
    assert result["answer"] == "\n\n".join(paragraphs)
    assert frames[-1]["final"] == result["answer"]
    assert "".join(frame["chunk"] for frame in frames if "chunk" in frame) == result["answer"]
    assert [citation["id"] for citation in frames[-1]["citations"]] == [identifier]
    assert QA_PROMPT_TEMPLATE.format(retrieved_chunks="notes", user_query=body["question"]).count(
        "Illustrative example:"
    ) == 1
