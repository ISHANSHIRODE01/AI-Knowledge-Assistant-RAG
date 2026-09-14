"""
Build a retrieval evaluation set from the indexed corpus.

The honest problem with RAG evaluation
-------------------------------------
Proper evaluation needs human relevance judgements, which this project does not
have. Rather than skip evaluation (the previous state) or invent numbers, this
module builds a *synthetic but non-circular* test set and is explicit about
what that can and cannot prove.

Two strategies are provided.

1. `passage_recovery` — for each sampled chunk, an LLM writes a question that
   the chunk answers. The chunk is the single relevant document. This measures
   whether the retriever can find a known passage from a natural-language
   question about it.

   **Its limitation, stated plainly:** questions are generated *from* the
   passage, so they inherit its vocabulary. This inflates lexical retrieval
   (BM25) relative to real user queries, which paraphrase. Treat the absolute
   numbers as an upper bound and use them for *comparing configurations*
   (dense vs hybrid vs reranked) rather than as an absolute capability claim.

2. `title_query` — uses the paper title as the query, with all chunks from that
   paper marked relevant. Fully deterministic, no LLM required, no vocabulary
   leakage from the chunk body. Weaker as a proxy for real questions but a
   useful cross-check: if hybrid beats dense on strategy 1 but not strategy 2,
   the gain was probably vocabulary overlap rather than genuine improvement.

Running both and reporting both is the point.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

QGEN_PROMPT = """You are building a retrieval benchmark for a research-paper search system.

Read the passage below and write ONE specific question that this passage answers.

Rules:
- The question must be answerable from this passage alone.
- Paraphrase. Do NOT reuse distinctive phrases verbatim from the passage — a
  question that copies the passage's wording makes the benchmark trivially easy
  and therefore useless.
- Ask about the substance (a method, a result, a definition), not about the
  document ("what does this paper say").
- Output only the question, nothing else.

Passage:
\"\"\"{passage}\"\"\"

Question:"""


@dataclass
class EvalExample:
    query_id: str
    query: str
    relevant_doc_ids: list[str]
    strategy: str
    source_title: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _chunk_id(doc, idx: int) -> str:
    """Stable id for a chunk: prefer explicit metadata, else positional."""
    meta = getattr(doc, "metadata", {}) or {}
    for key in ("chunk_id", "id", "_id"):
        if meta.get(key):
            return str(meta[key])
    return f"chunk_{idx}"


def load_corpus(index_path: str | None = None):
    """Load the FAISS index and return (ordered chunk list, id list)."""
    from backend.app.core.config import settings
    from backend.app.vector_store.faiss_store import FAISSIndexStore

    store = FAISSIndexStore(embedding_provider=settings.EMBEDDING_PROVIDER)
    store.load_index(index_path or settings.FAISS_INDEX_PATH)

    docs = list(store.vector_store.docstore._dict.values())
    ids = [_chunk_id(d, i) for i, d in enumerate(docs)]
    logger.info("Loaded %d chunks from index", len(docs))
    return store, docs, ids


def build_passage_recovery(
    docs, ids, n: int, seed: int, min_chars: int = 300
) -> list[EvalExample]:
    """Generate questions from sampled chunks using the configured LLM."""
    from backend.app.rag.generator import LLMGenerator

    rng = random.Random(seed)
    candidates = [
        i for i, d in enumerate(docs) if len(d.page_content.strip()) >= min_chars
    ]
    if not candidates:
        raise ValueError(f"no chunks with >= {min_chars} chars; corpus may be empty")

    picked = rng.sample(candidates, min(n, len(candidates)))
    llm = LLMGenerator().llm

    out: list[EvalExample] = []
    for rank, idx in enumerate(picked):
        doc = docs[idx]
        passage = doc.page_content.strip()[:1500]
        try:
            resp = llm.invoke(QGEN_PROMPT.format(passage=passage))
            question = (getattr(resp, "content", str(resp)) or "").strip().split("\n")[0]
            question = question.lstrip("0123456789.:- ").strip().strip('"')
        except Exception as exc:
            logger.warning("question generation failed for chunk %s: %s", idx, exc)
            continue

        if len(question) < 15:
            logger.warning("discarding degenerate question: %r", question)
            continue

        out.append(
            EvalExample(
                query_id=f"pr_{rank:04d}",
                query=question,
                relevant_doc_ids=[ids[idx]],
                strategy="passage_recovery",
                source_title=(doc.metadata or {}).get("title", ""),
            )
        )
        if (rank + 1) % 10 == 0:
            logger.info("generated %d/%d questions", rank + 1, len(picked))

    return out


def build_title_query(docs, ids, n: int, seed: int) -> list[EvalExample]:
    """Use paper titles as queries; all chunks of that paper are relevant."""
    by_title: dict[str, list[str]] = {}
    for i, d in enumerate(docs):
        title = ((d.metadata or {}).get("title") or "").strip()
        if title and title != "__placeholder__":
            by_title.setdefault(title, []).append(ids[i])

    usable = {t: c for t, c in by_title.items() if len(t.split()) >= 3}
    if not usable:
        logger.warning("no usable titles in metadata; skipping title_query strategy")
        return []

    rng = random.Random(seed)
    titles = rng.sample(sorted(usable), min(n, len(usable)))
    return [
        EvalExample(
            query_id=f"tq_{i:04d}",
            query=t,
            relevant_doc_ids=usable[t],
            strategy="title_query",
            source_title=t,
        )
        for i, t in enumerate(titles)
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description="Build a RAG retrieval eval set")
    ap.add_argument("--n-passage", type=int, default=50)
    ap.add_argument("--n-title", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--index-path", default=None)
    ap.add_argument("--output", default="evaluation/data/eval_set.json")
    ap.add_argument(
        "--skip-llm",
        action="store_true",
        help="only build the deterministic title_query set (no API key needed)",
    )
    args = ap.parse_args()

    _, docs, ids = load_corpus(args.index_path)

    examples: list[EvalExample] = []
    examples += build_title_query(docs, ids, args.n_title, args.seed)
    if not args.skip_llm:
        examples += build_passage_recovery(docs, ids, args.n_passage, args.seed)
    else:
        logger.info("--skip-llm set: passage_recovery strategy skipped")

    if not examples:
        raise SystemExit("no examples built; is the index populated and does metadata carry titles?")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    payload = {
        "meta": {
            "n_examples": len(examples),
            "n_corpus_chunks": len(docs),
            "seed": args.seed,
            "strategies": sorted({e.strategy for e in examples}),
            "caveat": (
                "Synthetic relevance judgements, no human annotation. "
                "passage_recovery questions are LLM-generated from the target "
                "passage and therefore share vocabulary with it, which favours "
                "lexical retrieval. Use for comparing configurations, not as an "
                "absolute capability measure."
            ),
        },
        "examples": [e.to_dict() for e in examples],
    }
    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)

    counts: dict[str, int] = {}
    for e in examples:
        counts[e.strategy] = counts.get(e.strategy, 0) + 1
    logger.info("wrote %d examples to %s %s", len(examples), args.output, counts)


if __name__ == "__main__":
    main()
