from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.messages import AIMessage, AIMessageChunk

from backend.app import main
from backend.app.core.config import settings
from backend.app.rag import generator, retriever
from backend.app.services.document_loader import DocumentLoaderService
from backend.app.vector_store import faiss_store

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "demo-corpus-v1.json"


class StubChat:
    def __init__(self, **kwargs):
        pass

    def invoke(self, messages):
        if isinstance(messages, str):
            return AIMessage(content="")
        assert "Evidence code: nebula-42" in messages[-1].content
        return AIMessage(content="The evidence code is nebula-42.")

    async def astream(self, messages):
        yield AIMessageChunk(content=self.invoke(messages).content)


@pytest.fixture()
def demo(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "FAISS_INDEX_PATH", str(tmp_path / "index"))
    monkeypatch.setattr(settings, "DEMO_CORPUS_PATH", "")
    monkeypatch.setattr(settings, "INGEST_API_KEY", "")
    monkeypatch.setattr(settings, "MAX_UPLOAD_BYTES", 1024)
    monkeypatch.setattr(faiss_store, "get_embedding_model", lambda _: DeterministicFakeEmbedding(size=16))
    monkeypatch.setattr(generator, "ChatGroq", StubChat)
    monkeypatch.setattr(retriever.DocumentRetriever, "_load_cross_encoder", lambda self: None)


def test_ingest_retrieve_query_and_stream(demo, monkeypatch):
    monkeypatch.setattr(
        DocumentLoaderService,
        "load_arxiv",
        lambda query, max_docs: [
            Document(
                page_content="Evidence code: nebula-42",
                metadata={"title": "Smoke test paper", "source": "arxiv:demo"},
            )
        ],
    )
    request = {"query": "smoke test", "max_docs": 1}
    key = {"X-Ingest-API-Key": "demo-test-key"}
    with TestClient(main.app) as client:
        assert client.get("/api/v1/health").status_code == 200
        assert client.get("/api/v1/ready").status_code == 503
        assert client.post("/api/v1/query", json={"question": "Evidence code?"}).status_code == 503
        assert client.post("/api/v1/ingest/arxiv", json=request).status_code == 403

        monkeypatch.setattr(settings, "INGEST_API_KEY", "demo-test-key")
        assert client.post("/api/v1/ingest/arxiv", json=request).status_code == 401
        oversized = {"file": ("large.pdf", b"%PDF-" + b"x" * 1024, "application/pdf")}
        assert client.post("/api/v1/ingest", headers=key, files=oversized).status_code == 413

        response = client.post("/api/v1/ingest/arxiv", headers=key, json=request)
        assert response.status_code == 200, response.text
        assert response.json()["chunks"] == 1
        assert client.get("/api/v1/ready").status_code == 200
        assert main.rag_pipeline.retriever.bm25 is not None
        assert main.vector_store.search("Evidence code?")[0].page_content == "Evidence code: nebula-42"

        question = {"question": "What is the evidence code?"}
        answer = client.post("/api/v1/query", json=question)
        assert answer.status_code == 200, answer.text
        assert "nebula-42" in answer.json()["answer"]
        assert answer.json()["citations"][0]["title"] == "Smoke test paper"
        stream = client.post("/api/v1/stream", json=question)
        assert stream.status_code == 200
        assert stream.headers["content-type"].startswith("text/event-stream")
        assert '"is_final": true' in stream.text and "nebula-42" in stream.text


def test_demo_bootstraps_and_reloads_index(demo, monkeypatch):
    monkeypatch.setattr(settings, "DEMO_CORPUS_PATH", str(FIXTURE))
    for _ in range(2):
        with TestClient(main.app) as client:
            assert client.get("/api/v1/ready").status_code == 200
            assert len(client.get("/api/v1/documents").json()["documents"]) == 3
