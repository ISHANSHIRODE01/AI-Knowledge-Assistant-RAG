import json

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from backend.app import main
from backend.app.core.config import settings
from backend.app.vector_store import faiss_store
from scripts.build_showcase_corpus import build_snapshot


def test_snapshot_prefers_latest_version_and_rejects_incomplete_fetch(tmp_path):
    record = {"id": "2004.04906v2", "title": "Paper", "abstract": "Older abstract",
              "authors": "A. Author", "published": "2020-04-10", "categories": "cs.CL"}
    raw = tmp_path / "raw.json"
    raw.write_text(json.dumps([record, {**record, "id": "2004.04906v3", "abstract": "Current abstract"}]))
    destination = tmp_path / "snapshot.json"
    with pytest.raises(ValueError, match="found 1"):
        build_snapshot([raw], destination, 2)
    assert not destination.exists()
    assert build_snapshot([raw], destination, 1) == 1
    added = json.loads(destination.read_text(encoding="utf-8"))[-1]
    assert added["metadata"]["source"] == "arxiv:2004.04906v3"
    assert "Current abstract" in added["text"]


def test_bundled_index_used_until_a_local_generation_is_persisted(tmp_path, monkeypatch):
    monkeypatch.setattr(faiss_store, "get_embedding_model", lambda _: DeterministicFakeEmbedding(size=16))
    monkeypatch.setattr(settings, "FAISS_INDEX_PATH", str(tmp_path / "local"))
    monkeypatch.setattr(settings, "BUNDLED_INDEX_PATH", str(tmp_path / "bundle"))
    monkeypatch.setattr(main, "RAGPipeline", lambda store: object())
    store = faiss_store.FAISSIndexStore()
    store.create_from_chunks([Document(page_content="Bundle", metadata={"title": "Bundled paper"})])
    store.save_index(settings.BUNDLED_INDEX_PATH)
    with TestClient(main.app) as client:
        assert client.get("/api/v1/ready").status_code == 200
        assert client.get("/api/v1/documents").json()["documents"][0]["title"] == "Bundled paper"
    store.create_from_chunks([Document(page_content="Local", metadata={"title": "Local paper"})])
    store.save_index(settings.FAISS_INDEX_PATH)
    with TestClient(main.app) as client:
        assert client.get("/api/v1/documents").json()["documents"][0]["title"] == "Local paper"


def test_hybrid_context_prefers_diverse_papers(monkeypatch):
    from backend.app.rag.retriever import DocumentRetriever

    monkeypatch.setattr(faiss_store, "get_embedding_model", lambda _: DeterministicFakeEmbedding(size=16))
    monkeypatch.setattr(settings, "ENABLE_RERANKER", False)
    store = faiss_store.FAISSIndexStore()
    papers = ["arxiv:2004.04906"] * 4 + ["arxiv:2004.12832", "arxiv:2005.11401"]
    docs = [Document(page_content=f"passage {i}", metadata={"source": paper})
            for i, paper in enumerate(papers)]
    monkeypatch.setattr(store, "search_with_scores", lambda *args, **kwargs: [(doc, 0) for doc in docs])
    retriever = DocumentRetriever(store)
    assert retriever.retrieve("question", mode="hybrid", k=4) == [docs[i] for i in (0, 1, 4, 5)]
    assert len(retriever.retrieve("question", mode="hybrid", k=6)) == 6
