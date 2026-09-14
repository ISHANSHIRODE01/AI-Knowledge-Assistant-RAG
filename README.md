# AI Knowledge Assistant — RAG over arXiv Papers

A retrieval-augmented generation system that answers questions over research papers using **hybrid dense + sparse retrieval** followed by **cross-encoder reranking**, with a **measured** evaluation of every component so it's obvious which parts earn their cost.

- FastAPI backend, React frontend, FAISS + BM25, Groq-hosted Llama 3.3 70B, all cited answers streamed via SSE.
- Full ablation harness in `evaluation/` with hand-verified metric implementations and reproducible numbers on a real corpus.

---

## Measured retrieval performance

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
python scripts/build_vector_db.py
python evaluation/build_dataset.py --skip-llm --n-title 100
python evaluation/run_eval.py
# writes evaluation/results/RETRIEVAL_REPORT.md and retrieval_results.json
```

---

## Architecture

```mermaid
graph LR
    UI[React chat] -->|SSE| API[FastAPI]
    API --> Retriever
    subgraph Retriever
      Dense[FAISS<br/>MiniLM-L6-v2]
      Sparse[BM25]
      Rerank[Cross-encoder<br/>ms-marco-MiniLM-L-6-v2]
      Dense --> Rerank
      Sparse --> Rerank
    end
    Rerank -->|top-k chunks + citations| Gen[Groq Llama-3.3-70B]
    Gen -->|streamed tokens| API
```

Ingestion is a separate offline pipeline:

```
fetch_arxiv.py  ->  prepare_documents.py  ->  build_vector_db.py  ->  data/faiss_index/
```

The UI also supports online ingestion via `POST /api/v1/ingest` (PDF upload) and `POST /api/v1/ingest/arxiv` (arXiv query), which add to the existing index.

---

## Components

**Retrieval (`backend/app/rag/retriever.py`)**
Multi-query expansion, hybrid FAISS + BM25 union, cross-encoder rerank with `cross-encoder/ms-marco-MiniLM-L-6-v2`, chunk-level dedup. `MAX_CONTEXT_CHUNKS = 6` is what's actually passed to the LLM.

**Generation (`backend/app/rag/generator.py`)**
`langchain-groq` `ChatGroq` with `llama-3.3-70b-versatile`, temperature 0.0, streamed via FastAPI SSE. The system prompt is deliberately narrow — the model may only cite from the retrieved context.

**Vector store (`backend/app/vector_store/faiss_store.py`)**
Thin wrapper around LangChain-FAISS. Note: this source package **used to be gitignored by accident** — a bare `vector_store/` pattern in `.gitignore` matched both the intended root-level artifact directory *and* the source package at `backend/app/vector_store/`, so a fresh clone raised `ModuleNotFoundError` on startup. The pattern is now anchored (`/vector_store/`) and this module is committed.

**Evaluation (`evaluation/`)**
Metrics implemented from definitions (with hand-computed unit tests), an eval-set builder that documents its own limitations, and an ablation harness that reports latency alongside quality. `tests/test_retrieval_metrics.py` covers 33 cases with expected values derived by hand in comments (not by running the code — a metric module is the one place where a silent bug is most dangerous).

---

## Tech stack

- **Backend**: FastAPI, LangChain, Groq (`llama-3.3-70b-versatile`), FAISS, `rank-bm25`, `sentence-transformers` (cross-encoder reranking).
- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2`, 384-dim, cosine similarity via normalised vectors.
- **Frontend**: React 18, TailwindCSS, `react-markdown` (renders LaTeX and code).
- **Infra**: Docker Compose for dev.
- **Config**: `pydantic-settings` (`backend/app/core/config.py`).

Weights are **not** committed. The embedding and reranker models download from HuggingFace on first use (about 90 MB and 90 MB respectively), cached in `~/.cache/huggingface`. A previous commit had ~180 MB of weights checked in, one of which turned out to have a corrupted classifier head — deleting them from the repo also fixed a silent-bad-rerank bug.

---

## Setup

Prerequisites: Python 3.10+, Node 18+, a Groq API key.

```bash
# 1. environment
cp .env.example .env       # then edit GROQ_API_KEY

# 2. backend
python -m venv .venv && source .venv/bin/activate
pip install -r backend/requirements.txt
python scripts/fetch_arxiv.py --per-category 175    # ~5 min, arxiv API rate limit
python scripts/prepare_documents.py
python scripts/build_vector_db.py                    # ~3 min on CPU
uvicorn backend.app.main:app --reload --port 8000

# 3. frontend
cd frontend && npm install && npm start              # http://localhost:3000
```

Or with Docker:

```bash
docker-compose up --build
```

---

## Repository layout

```
backend/            FastAPI app: api/, core/, rag/, services/, vector_store/
frontend/           React chat UI
scripts/            fetch_arxiv.py, prepare_documents.py, build_vector_db.py
evaluation/         metrics.py, build_dataset.py, run_eval.py, results/
tests/              test_retrieval_metrics.py
```

---

## Known limitations (stated because the alternative is misleading)

- Relevance judgements are **synthetic**. Title queries are deterministic but a weak proxy for the questions real users ask. Passage-recovery questions share vocabulary with their target passage and inflate lexical retrieval. Neither is a substitute for annotated data — they exist so you can measure *relative* differences between configurations, not claim an absolute capability number.
- The rerank latency (p50 ≈ 1.7 s) is significant. A production deployment should stream initial hits and rerank asynchronously.
- The corpus is small (2 718 chunks). Retrieval numbers at 1M+ chunks will look different; add a bigger corpus with `--per-category 500+` before drawing conclusions about scaling.
- MRR = 1.0 in the table is *not* impressive — it reflects that title tokens are extremely discriminative on this eval set. Report recall/nDCG differences, not MRR.

---

## License

MIT. See `LICENSE`.
