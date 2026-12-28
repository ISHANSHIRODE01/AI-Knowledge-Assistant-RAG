import re
from pathlib import Path

import pytest
from groq import RateLimitError
from httpx import Request, Response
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
        prompt = messages[-1].content
        if "Simulate a quota error" in prompt:
            response = Response(429, headers={"Retry-After": "864"}, request=Request("POST", "https://api.groq.com"))
            raise RateLimitError("Quota exhausted", response=response, body=None)
        if "What is missing?" in prompt or "Give a fabricated answer" in prompt:
            return AIMessage(content="A fabricated answer. [P-000000000000]")
        identifier = re.search(r'P-[0-9a-f]{12}', prompt)[0]
        return AIMessage(content=f"The evidence code is nebula-42. [{identifier}]")

    async def astream(self, messages):
        answer = self.invoke(messages).content
        # Exercise lines and citation markers split across provider deltas.
        for offset in range(0, len(answer), 7):
            yield AIMessageChunk(content=answer[offset:offset + 7])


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
                metadata={"title": "Smoke test paper", "source": "arxiv:2005.11401v4"},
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
        assert main.rag_pipeline.retriever.lexical_search("nebula", 1)[0].page_content == "Evidence code: nebula-42"
        repeated = client.post("/api/v1/ingest/arxiv", headers=key, json=request)
        assert repeated.json()["chunks"] == 0
        assert main.vector_store.chunk_count() == 1
        assert main.vector_store.search("Evidence code?")[0].page_content == "Evidence code: nebula-42"

        question = {"question": "What is the evidence code?"}
        answer = client.post("/api/v1/query", json=question)
        assert answer.status_code == 200, answer.text
        assert "nebula-42" in answer.json()["answer"]
        citation = answer.json()["citations"][0]
        assert citation["title"] == "Smoke test paper"
        assert citation["url"] == "https://arxiv.org/abs/2005.11401v4"
        assert citation["snippet"] == "Evidence code: nebula-42"
        assert f"[{citation['id']}]" in answer.json()["answer"]
        assert not answer.json()["abstained"]
        missing = client.post("/api/v1/query", json={"question": "What is missing?"}).json()
        assert missing["abstained"] and missing["citations"] == []
        unsupported = client.post("/api/v1/stream", json={"question": "Give a fabricated answer"})
        assert '"abstained": true' in unsupported.text
        assert 'P-000000000000' not in unsupported.text
        quota = {"question": "Simulate a quota error"}
        limited = client.post("/api/v1/query", json=quota)
        assert limited.status_code == 429
        assert limited.headers["Retry-After"] == "864"
        limited_stream = client.post("/api/v1/stream", json=quota)
        assert '"code": "rate_limited"' in limited_stream.text
        assert '"abstained"' not in limited_stream.text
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


def test_failed_publish_keeps_existing_indexes_and_restarts(demo, monkeypatch):
    from langchain_community.vectorstores import FAISS

    monkeypatch.setattr(settings, "DEMO_CORPUS_PATH", str(FIXTURE))
    doc = Document(page_content="Original protocol violet falcon",
                   metadata={"source": "arxiv:2301.00001", "title": "Protocol"})
    replacement = Document(page_content="Replacement protocol amber swallow", metadata=doc.metadata)
    with TestClient(main.app):
        retriever = main.rag_pipeline.retriever
        assert retriever.publish([doc]) == 1
        pointer = Path(settings.FAISS_INDEX_PATH) / "CURRENT"
        generation = pointer.read_text()
        with monkeypatch.context() as attempt:
            def fail_after_writing(self, directory):
                (Path(directory) / "index.faiss").write_bytes(b"partial")
                raise OSError("simulated disk error")
            attempt.setattr(FAISS, "save_local", fail_after_writing)
            with pytest.raises(OSError):
                retriever.publish([replacement])
        assert pointer.read_text() == generation
        assert retriever.lexical_search("violet falcon", 1)[0].page_content == doc.page_content
        assert not retriever.lexical_search("amber swallow", 1)
        assert retriever.publish([replacement]) == 1
        assert main.vector_store.chunk_count() == 4
    with TestClient(main.app):
        retriever = main.rag_pipeline.retriever
        assert not retriever.lexical_search("violet falcon", 1)
        assert retriever.lexical_search("amber swallow", 1)[0].page_content == replacement.page_content
        assert replacement.page_content in {d.page_content for d in main.vector_store.search("amber swallow", 4)}
