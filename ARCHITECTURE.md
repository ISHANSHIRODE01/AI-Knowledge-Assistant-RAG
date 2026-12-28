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
- Dense search uses local MiniLM embeddings and FAISS. BM25 uses the same
  passage collection. Hybrid mode fuses both rankings, and reranked mode
  applies a cross-encoder to a bounded shortlist. The standalone Docker image
  defaults to hybrid for the Render Free instance.
- Ingestion stages a replacement FAISS index and its matching BM25 index while
  holding a single writer lock. Both FAISS files go into an immutable generation
  directory. An atomic `CURRENT` pointer replacement commits that generation
  before the in-memory pair becomes visible. Startup rebuilds BM25 from the
  committed FAISS document store. Legacy index directories remain readable.
  Offline rebuilds use the same generation format and take effect on restart.
- An ingested document is identified by its arXiv ID or PDF content hash.
  Chunks have stable passage IDs derived from document identity, arXiv version,
  page, and text. Re-ingesting unchanged passages reuses the current generation.
- Groq receives the question and labeled context excerpts. Each accepted claim
  ends in one or more valid IDs from that context. The API streams complete
  citation-checked claims and returns only the cited passages. The client makes
  the markers clickable and opens the exact indexed excerpt beside its paper
  link, when one is available. The API returns an explicit abstention when no
  supported-format claim is emitted.
- The format check enforces that citations resolve to the provided context.
  Citation entailment is evaluated separately against labeled evidence.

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
