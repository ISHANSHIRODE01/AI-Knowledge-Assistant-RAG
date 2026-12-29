# AI Knowledge Assistant — RAG over arXiv Papers

A research assistant that combines semantic and keyword search and streams
answers with clickable passage citations. Each citation opens the exact indexed
excerpt and its arXiv paper link when available. The assistant gives an explicit
insufficient-evidence response when the corpus lacks an answer.

[Try the live demo](https://ai-knowledge-assistant-rag.onrender.com/) |
[Portfolio case study](https://ishan-portfolio-two-psi.vercel.app/projects/1) |
[Serving benchmark](evaluation/SERVING_REPORT.md)

Ask **How do DPR and ColBERT differ in what they store and compare for a passage?**
The read-only showcase ships with **602 arXiv abstracts** and curated notes.
The index contains **2,917 passages** across recent and foundational AI research.
Click citations for the indexed excerpt and a link to the original paper PDF.
See the [corpus snapshot and scale check](fixtures/ARXIV_SHOWCASE.md).

- **Retrieval and generation:** FAISS and BM25, optional MiniLM cross-encoder,
  and GPT-OSS 120B served through Groq. The Render showcase uses hybrid retrieval.
- **Index updates:** Ingestion publishes a matching FAISS and BM25 generation.
  Unchanged re-ingestion adds no duplicate passages.
- **Stack:** FastAPI, React, Docker, GitHub Actions, and Render.

## Serving benchmark

The [serving evaluation](evaluation/run_serving_eval.py) exercises the same retriever
and streamed answer pipeline as the API. It pairs [48 questions with manually assigned passage labels](evaluation/research-questions-v1.json)
with a [versioned corpus](fixtures/research-corpus-v1.json) of 19 passages, including
curated notes for eight arXiv papers. The questions cover terminology, paraphrases,
cross-paper comparisons, and questions the corpus cannot answer. Exact-title
lookup is reported separately. See the [benchmark report](evaluation/SERVING_REPORT.md).

| Serving configuration | Recall@6 | nDCG@6 | p95 retrieval |
| --- | ---: | ---: | ---: |
| Dense | 98.4% | 0.865 | 13 ms |
| Hybrid | 100% | 0.928 | 14 ms |
| Reranked | 100% | 0.958 | 446 ms |

Recall and ranking scores cover 32 answerable non-title queries on the frozen
19-passage corpus. Retrieval latency excludes answer generation. The report
records 71 completed generation streams and the remaining Groq quota gaps.

```bash
python -m evaluation.run_serving_eval
# For a local retrieval-only run that does not call Groq:
python -m evaluation.run_serving_eval --retrieval-only
```

## Historical retrieval experiment

Corpus: 561 arXiv papers (cs.AI, cs.LG, cs.CL, cs.CV), chunked into 2,718 pieces of 500 characters with 100-character overlap.
Eval: 100 title-query examples (a paper title is the query; all chunks of that paper are the ground-truth set). Macro-averaged across queries.

| config           | recall@1 | recall@5 | recall@10 | nDCG@10 |   MRR |   MAP | p50 ms | p95 ms |
|------------------|---------:|---------:|----------:|--------:|------:|------:|-------:|-------:|
| `dense` (FAISS)  |    0.224 |    0.733 |     0.800 |   0.842 | 1.000 | 0.760 |     16 |     19 |
| `bm25`           |    0.224 |    0.637 |     0.684 |   0.752 | 1.000 | 0.640 |      6 |      9 |
| `hybrid`         |    0.224 |    0.739 |     0.826 |   0.855 | 1.000 | 0.771 |     24 |     28 |
| `hybrid_rerank`  |    0.224 |    0.803 |     0.856 |   0.891 | 1.000 | 0.834 |  1 661 |  2 272 |

What this actually tells you:

- Hybrid on top of dense adds **+0.006 recall@5** — noise. On this eval set the sparse union is not the reason retrieval improves.
- Cross-encoder rerank of the union adds **+0.070 recall@5 and +0.049 nDCG@10** over pure dense, at **+1 645 ms p50 latency**. On a chat UX you'd stream first-pass hits and swap in reranked results, not block on rerank.
- MRR = 1.000 across all configs because for title queries a chunk from the target paper always lands at rank 1; the interesting variation is at recall@5/@10, which is what to look at.
- These numbers are for **title queries**. A separate `passage_recovery` strategy exists in `evaluation/build_dataset.py` (LLM-generates a paraphrased question from each passage); it needs a `GROQ_API_KEY` to run and its numbers should be treated as an upper bound because generated questions inherit vocabulary from the passage.

Reproduce:

```bash
python scripts/fetch_arxiv.py --per-category 175
python scripts/prepare_documents.py
python -m scripts.build_vector_db
python evaluation/build_dataset.py --skip-llm --n-title 100
python evaluation/run_eval.py
# writes evaluation/results/RETRIEVAL_REPORT.md and retrieval_results.json
```

---

## Architecture

The React UI uses FastAPI to stream complete claims with inline passage citations.
Dense and BM25 rankings share one corpus. An optional cross-encoder reranks a
bounded shortlist, and Groq receives up to six passages by default. Click a
citation to see the exact indexed excerpt and its arXiv paper link when available.
The API abstains when it cannot produce a claim with an eligible citation.

Administrators can ingest PDFs or arXiv papers through the guarded API. Each
successful update publishes a matching FAISS and BM25 view. See the
[architecture and endpoint reference](ARCHITECTURE.md).

## Run the showcase

Use Docker Compose and a Groq API key for a local chat session. To check retrieval
without a provider key, follow the [offline smoke suite](#local-development-and-verification).

1. Copy `.env.example` to `.env` and set `GROQ_API_KEY`.
2. From the repository root run `docker compose up --build`.
3. Open `http://localhost:8000` and ask **How do DPR and ColBERT differ in what they store and compare for a passage?**

Check [readiness](http://localhost:8000/api/v1/ready) before sending the first
question. If [health](http://localhost:8000/api/v1/health) responds while the
index is loading, follow startup with `docker compose logs -f`. Once ready,
open a citation and compare the claim with its passage. Stop the stack with
`docker compose down` to preserve the named volumes.

The Docker build prepares the [expanded arXiv snapshot](fixtures/ARXIV_SHOWCASE.md)
with a bundled FAISS index and embedding model. Startup reads that index and
rebuilds BM25 from its stored passages. A persisted local index takes precedence.
The original 19-passage corpus remains available for repeatable benchmark runs.

### Stack and host configuration

| Layer | Runtime |
| --- | --- |
| UI | React 18, Tailwind 3, production build with Node 22 |
| API | Python 3.11, FastAPI, Uvicorn, server-sent events |
| Retrieval | LangChain, FAISS CPU, BM25, MiniLM embeddings and cross-encoder reranking |
| Generation | Groq, model defaults to `openai/gpt-oss-120b` |
| Storage | Local FAISS files and a Hugging Face model cache |

Deploy one Docker web service using the repository root as its build context and
`backend/Dockerfile` as its Dockerfile. The container serves the UI and API on
the same origin and listens on `PORT` (default `8000`). Configure the host health
check on `/api/v1/ready`. `/api/v1/health` is a liveness endpoint. Allow the
first start time to download model weights. Use one replica for the local
index. Attach writable storage at `/app/data` if you need to retain ingestion
across redeploys. The service loads the image-bundled snapshot on a fresh filesystem. Administrative ingestion
builds a new FAISS/BM25 generation before committing it. Identical re-ingestion
is a no-op. Updated documents replace their previous passages. Older generation
directories are retained on persistent storage for recovery.

| Setting | Where and when to set it |
| --- | --- |
| `GROQ_API_KEY` | Required runtime secret for live answers |
| `GROQ_MODEL` | Optional runtime override for the Groq model |
| `INGEST_API_KEY` | Optional server-side secret. An empty value disables ingestion |
| `ENABLE_RERANKER` | Optional. The standalone image disables the cross-encoder for low-memory hosts. Compose and local Python enable it |
| `MAX_UPLOAD_BYTES` | Optional runtime PDF limit, defaults to 10 MiB |
| `BUNDLED_INDEX_PATH` | Image-bundled index used when a local index is absent |
| `DEMO_CORPUS_PATH` | Optional seed corpus for local Python startup without a bundled index |
| `EMBEDDINGS_LOCAL_ONLY` | Use cached embedding weights. Enabled in the image |
| `FAISS_INDEX_PATH` | Runtime index directory. Defaults to `data/faiss_index` |
| `REACT_APP_API_URL` | Frontend build-time URL. Defaults to the same-origin `/api/v1` |
| `CORS_ORIGINS` | Runtime JSON array of allowed origins for a separately hosted frontend |

Send `X-Ingest-API-Key` only from an administrative client when ingestion is
enabled. Use `POST /api/v1/ingest` with a multipart PDF field named `file`, or
`POST /api/v1/ingest/arxiv` with a `query` and optional `max_docs`. Keep the
showcase in read-only mode by leaving the ingestion secret blank. On a public
host, apply request quotas to query and stream routes at the ingress to control
Groq usage.

### Local development and verification

Use Python 3.11 and Node 22. Install `backend/requirements.txt` in a virtual
environment, set `GROQ_API_KEY` and `DEMO_CORPUS_PATH=fixtures/research-corpus-v1.json`
in the root `.env`. Set `FAISS_INDEX_PATH=data/demo_index` to keep the demo separate from the benchmark, then run `python -m uvicorn backend.app.main:app --reload`
from the repository root. In `frontend/`, run `npm ci` and `npm start` to use
the development proxy on port 3000.

For the offline smoke suite, run `python -m pip install -r backend/requirements-test.txt`
and `python -m pytest -q` from the repository root. CI runs that suite and the
production frontend build and checks the Docker build. The smoke tests use real FAISS and BM25 with
deterministic embeddings and a stubbed LLM. To build a separate arXiv index,
follow the retrieval reproduction commands above and set `FAISS_INDEX_PATH`
to that index directory.

## Repository layout

```
backend/            FastAPI app: api/, core/, rag/, services/, vector_store/
frontend/           React chat UI
scripts/            fetch_arxiv.py, prepare_documents.py, build_vector_db.py
evaluation/         metrics.py, build_dataset.py, run_eval.py, results/
tests/              test_demo_smoke.py, test_retrieval_metrics.py
```

---

## Evaluation limits

- Relevance judgements are **synthetic**. Title queries are deterministic but a weak proxy for the questions real users ask. Passage-recovery questions share vocabulary with their target passage and inflate lexical retrieval. Neither is a substitute for annotated data — they exist so you can measure *relative* differences between configurations, not claim an absolute capability number.
- The rerank latency (p50 ≈ 1.7 s) is significant. A production deployment should stream initial hits and rerank asynchronously.
- The corpus is small (2 718 chunks). Retrieval numbers at 1M+ chunks will look different; add a bigger corpus with `--per-category 500+` before drawing conclusions about scaling.
- MRR = 1.0 in the table is *not* impressive — it reflects that title tokens are extremely discriminative on this eval set. Report recall/nDCG differences, not MRR.

---

## License

MIT. See `LICENSE`.
