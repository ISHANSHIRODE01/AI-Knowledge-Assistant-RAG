# Architecture

The showcase runs a single FastAPI service that serves the compiled React client
and the API on the same origin. Local frontend development uses a proxy to
Uvicorn. See the [setup and environment reference](README.md#run-the-showcase).

```mermaid
flowchart LR
    Browser[React chat] --> API[FastAPI]
    Admin[Authenticated ingestion] --> API
    Fixture[Versioned demo corpus] --> Index
    API --> Retrieval[Dense and BM25 retrieval]
    Retrieval --> Index[Local FAISS index and document metadata]
    Retrieval --> Rerank[MiniLM cross-encoder]
    Rerank --> Groq[Groq generation]
    Groq --> API
```

## Index and query flow

- On startup, the service loads a local FAISS index or builds one from the
  configured demo fixture. Without either, it waits for administrative ingestion.
- The embedding model runs locally on CPU. FAISS stores vectors and metadata
  on disk. BM25 builds its in-memory index from the same document collection.
- Ingestion splits PDFs or arXiv documents into chunks, adds them to FAISS,
  refreshes BM25, and saves the index. Keep persisted indexes in trusted storage.
- For a question, the service expands search queries, merges dense and lexical
  candidates, reranks them when the cross-encoder is available, and supplies
  the selected passages to the Groq model. The UI sends recent conversation
  history with each request.
- Source metadata and excerpts come from the selected passages. The benchmark
  measures retrieval independently of answer generation.

## API

| Route | Behavior |
| --- | --- |
| `GET /api/v1/health` | Liveness |
| `GET /api/v1/ready` | HTTP 200 with a loaded, non-empty index, otherwise 503 |
| `GET /api/v1/documents` | Indexed document titles and sources |
| `POST /api/v1/query` | JSON answer and source metadata |
| `POST /api/v1/stream` | Source metadata, answer tokens, and final answer via SSE |
| `POST /api/v1/ingest/arxiv` | Admin-only arXiv search ingestion by `query` and optional `max_docs` |
| `POST /api/v1/ingest` | Admin-only multipart PDF ingestion with a configurable size limit |
