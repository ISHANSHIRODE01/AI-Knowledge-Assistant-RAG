# arXiv showcase snapshot v1

The public showcase bundles a dated arXiv abstract snapshot. The Docker build
creates the FAISS index and caches the embedding model. At startup, the service
loads that snapshot and builds BM25 from the same document store. A persisted
administrative index takes precedence over the bundled copy.

## Coverage

- Snapshot date: 2026-12-29 UTC.
- Recent abstracts: 570 deduplicated results fetched across cs.AI, cs.LG, cs.CL, and cs.CV.
- Foundational abstracts: 32 additional versioned papers.
- Existing showcase notes: 19 retained passages. Total index: 2,917 passages at the default splitter settings.
- Snapshot SHA-256: `7512afd360bc5ab0c973eee6b0ec90c8752e6c4dcf3fe691fd40b1ddcfc60de1`.

Abstracts are discovery metadata. Use the linked original PDFs for full-text
methods, tables, appendices, and proofs. The showcase stores descriptive arXiv
metadata under CC0 and links to PDFs hosted by arXiv. Thank you to arXiv for use
of its open access interoperability. [arXiv API terms](https://info.arxiv.org/help/api/tou.html)

## Offline scale check

On a local CPU, hybrid retrieval reached 0.891 exact-note Recall@6, 0.733 nDCG@6 and
0.953 paper-level Recall@6 at about 23 ms p95 across 32 answerable non-title questions from the original
benchmark. The questions retain their original exact note-passage labels, so
alternative relevant passages can count as misses. Hybrid search prefers at most
two passages per paper when enough papers are available, and fills from the
remaining passages for queries concentrated on one paper. The small-corpus score
remains a separate result. Three exact-title lookups for recently indexed
papers also found the expected paper in the top six. The scale check used
zero Groq calls.

## Build or refresh

Build from the committed snapshot using
`python -m scripts.build_vector_db --source fixtures/arxiv-showcase-v1.json --output data/showcase-index`.
For a fresh recent-paper snapshot, fetch with
`python -m scripts.fetch_arxiv --per-category 175 --min-papers 500`,
then run
`python -m scripts.build_showcase_corpus data/raw/arxiv_papers.json`.
The builder accepts additional recovered arXiv metadata files as positional
arguments. A refresh uses a new result set. Preserve the committed snapshot
when reproducing the measurements above.

Reproduce the offline scale check with
`python -m evaluation.run_corpus_check --index data/showcase-index`.
