"""
Retrieval ablation harness.

Answers the question an interviewer will ask about any hybrid RAG system:
*how do you know the reranker and BM25 are earning their cost?*

Configurations compared
-----------------------
    dense           FAISS vector search only
    bm25            BM25 lexical search only
    hybrid          union of dense + BM25, deduplicated
    hybrid_rerank   hybrid, then cross-encoder reranking (the shipped path)

Each is run over the same eval set with the same k values, and latency is
recorded alongside quality — a reranker that adds 2 points of nDCG for 400ms
per query is a real trade-off, not a free win, and the report shows both.

The comparison is deliberately independent of `DocumentRetriever` so that the
components can be isolated. It reuses the same FAISS store, the same BM25
tokenisation, and the same cross-encoder the production path uses.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.metrics import aggregate, evaluate_query  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

K_VALUES = (1, 3, 5, 10)


def _chunk_id(doc, idx: int) -> str:
    meta = getattr(doc, "metadata", {}) or {}
    for key in ("chunk_id", "id", "_id"):
        if meta.get(key):
            return str(meta[key])
    return f"chunk_{idx}"


class RetrievalBackends:
    """Builds the four retrieval strategies over one shared corpus."""

    def __init__(self, index_path: str | None = None, candidate_k: int = 50):
        from backend.app.core.config import settings
        from backend.app.vector_store.faiss_store import FAISSIndexStore

        self.settings = settings
        self.candidate_k = candidate_k

        self.store = FAISSIndexStore(embedding_provider=settings.EMBEDDING_PROVIDER)
        self.store.load_index(index_path or settings.FAISS_INDEX_PATH)

        self.docs = list(self.store.vector_store.docstore._dict.values())
        self.ids = [_chunk_id(d, i) for i, d in enumerate(self.docs)]
        self._id_of_content = {
            d.page_content: self.ids[i] for i, d in enumerate(self.docs)
        }
        logger.info("corpus: %d chunks", len(self.docs))

        from rank_bm25 import BM25Okapi

        # Same tokenisation as the production retriever, so the comparison is fair.
        self.bm25 = BM25Okapi([d.page_content.lower().split() for d in self.docs])

        self.cross_encoder = self._load_cross_encoder()

    def _load_cross_encoder(self):
        from sentence_transformers import CrossEncoder

        name = "cross-encoder/ms-marco-MiniLM-L-6-v2"
        local = os.path.join(os.getcwd(), self.settings.LOCAL_RERANKER_MODEL)
        if os.path.exists(local):
            name = local
        try:
            return CrossEncoder(name, max_length=512)
        except Exception as exc:
            logger.warning("cross-encoder unavailable (%s); rerank configs will be skipped", exc)
            return None

    # --- strategies -------------------------------------------------------

    def dense(self, query: str, k: int) -> list[str]:
        out = []
        for doc in self.store.search(query, k=k):
            cid = self._id_of_content.get(doc.page_content)
            if cid and cid not in out:
                out.append(cid)
        return out

    def bm25_search(self, query: str, k: int) -> list[str]:
        scores = self.bm25.get_scores(query.lower().split())
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self.ids[i] for i in order[:k] if scores[i] > 0]

    def hybrid(self, query: str, k: int) -> list[str]:
        """Interleave dense and sparse results (reciprocal-rank style union).

        Interleaving rather than score-summing avoids having to normalise an L2
        distance against a BM25 score, which are not on comparable scales.
        """
        d = self.dense(query, self.candidate_k)
        s = self.bm25_search(query, self.candidate_k)
        merged: list[str] = []
        for a, b in zip(d, s):
            for cid in (a, b):
                if cid not in merged:
                    merged.append(cid)
        for cid in d + s:
            if cid not in merged:
                merged.append(cid)
        return merged[:k]

    def hybrid_rerank(self, query: str, k: int) -> list[str]:
        if self.cross_encoder is None:
            return self.hybrid(query, k)

        candidates = self.hybrid(query, self.candidate_k)
        pos = {cid: i for i, cid in enumerate(self.ids)}
        pairs, keep = [], []
        for cid in candidates:
            i = pos.get(cid)
            if i is not None:
                pairs.append([query, self.docs[i].page_content])
                keep.append(cid)
        if not pairs:
            return []
        scores = self.cross_encoder.predict(pairs)
        ranked = sorted(zip(keep, scores), key=lambda x: x[1], reverse=True)
        return [cid for cid, _ in ranked[:k]]

    def all_configs(self) -> dict[str, Callable[[str, int], list[str]]]:
        cfgs = {
            "dense": self.dense,
            "bm25": self.bm25_search,
            "hybrid": self.hybrid,
        }
        if self.cross_encoder is not None:
            cfgs["hybrid_rerank"] = self.hybrid_rerank
        return cfgs


def run_config(
    name: str,
    fn: Callable[[str, int], list[str]],
    examples: Sequence[dict],
    max_k: int,
) -> dict[str, Any]:
    per_query, latencies = [], []

    for ex in examples:
        relevant = ex["relevant_doc_ids"]
        if not relevant:
            continue  # skip rather than score 0: a bad test entry, not a bad retriever
        t0 = time.perf_counter()
        retrieved = fn(ex["query"], max_k)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        m = evaluate_query(retrieved, relevant, K_VALUES)
        m["strategy"] = ex.get("strategy", "unknown")
        per_query.append(m)

    numeric = [{k: v for k, v in q.items() if isinstance(v, (int, float))} for q in per_query]
    agg = aggregate(numeric)

    lat_sorted = sorted(latencies)
    if lat_sorted:
        agg["latency_p50_ms"] = lat_sorted[len(lat_sorted) // 2]
        agg["latency_p95_ms"] = lat_sorted[min(int(len(lat_sorted) * 0.95), len(lat_sorted) - 1)]
        agg["latency_mean_ms"] = sum(lat_sorted) / len(lat_sorted)

    # Break results out per strategy so vocabulary-leakage effects are visible.
    by_strategy: dict[str, dict[str, float]] = {}
    for strat in {q["strategy"] for q in per_query}:
        subset = [
            {k: v for k, v in q.items() if isinstance(v, (int, float))}
            for q in per_query
            if q["strategy"] == strat
        ]
        by_strategy[strat] = aggregate(subset)

    logger.info(
        "%-16s recall@5=%.3f ndcg@10=%.3f mrr=%.3f p50=%.0fms",
        name,
        agg.get("recall@5", 0.0),
        agg.get("ndcg@10", 0.0),
        agg.get("mrr", 0.0),
        agg.get("latency_p50_ms", 0.0),
    )
    return {"overall": agg, "by_strategy": by_strategy, "n_queries": len(per_query)}


def format_report(results: dict[str, dict], meta: dict) -> str:
    lines = [
        "# Retrieval Evaluation Report",
        "",
        f"- Corpus chunks: **{meta.get('n_corpus_chunks', 'n/a')}**",
        f"- Eval queries: **{meta.get('n_examples', 'n/a')}**  "
        f"(strategies: {', '.join(meta.get('strategies', []))})",
        f"- k values: {', '.join(str(k) for k in K_VALUES)}",
        "",
        "## Caveat on relevance judgements",
        "",
        meta.get("caveat", "Synthetic judgements; no human annotation."),
        "",
        "## Overall (macro-averaged across queries)",
        "",
        "| config | recall@1 | recall@5 | recall@10 | nDCG@10 | MRR | MAP | p50 ms | p95 ms |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, res in results.items():
        a = res["overall"]
        lines.append(
            f"| `{name}` | {a.get('recall@1', 0):.3f} | {a.get('recall@5', 0):.3f} | "
            f"{a.get('recall@10', 0):.3f} | {a.get('ndcg@10', 0):.3f} | "
            f"{a.get('mrr', 0):.3f} | {a.get('ap', 0):.3f} | "
            f"{a.get('latency_p50_ms', 0):.0f} | {a.get('latency_p95_ms', 0):.0f} |"
        )

    strategies = sorted({s for r in results.values() for s in r["by_strategy"]})
    for strat in strategies:
        lines += [
            "",
            f"## Breakdown — `{strat}` queries",
            "",
            "| config | recall@5 | nDCG@10 | MRR |",
            "|---|---|---|---|",
        ]
        for name, res in results.items():
            a = res["by_strategy"].get(strat, {})
            lines.append(
                f"| `{name}` | {a.get('recall@5', 0):.3f} | "
                f"{a.get('ndcg@10', 0):.3f} | {a.get('mrr', 0):.3f} |"
            )

    if "dense" in results and "hybrid_rerank" in results:
        d = results["dense"]["overall"]
        h = results["hybrid_rerank"]["overall"]
        d_r5, h_r5 = d.get("recall@5", 0), h.get("recall@5", 0)
        delta = h_r5 - d_r5
        extra_ms = h.get("latency_p50_ms", 0) - d.get("latency_p50_ms", 0)
        lines += [
            "",
            "## Does the full pipeline earn its cost?",
            "",
            f"- recall@5: dense **{d_r5:.3f}** -> hybrid+rerank **{h_r5:.3f}** "
            f"({delta:+.3f}, {(delta / d_r5 * 100) if d_r5 else float('nan'):+.1f}%)",
            f"- added p50 latency: **{extra_ms:+.0f} ms**",
            "",
            (
                "The reranker justifies its latency on these queries."
                if delta > 0.02
                else "**The added complexity is not paying for itself on this eval set.** "
                "Reported as measured; the honest options are a better eval set, "
                "different candidate depth, or dropping the component."
            ),
        ]

    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Run retrieval ablations")
    ap.add_argument("--eval-set", default="evaluation/data/eval_set.json")
    ap.add_argument("--index-path", default=None)
    ap.add_argument("--candidate-k", type=int, default=50)
    ap.add_argument("--output-json", default="evaluation/results/retrieval_results.json")
    ap.add_argument("--output-md", default="evaluation/results/RETRIEVAL_REPORT.md")
    ap.add_argument("--configs", nargs="*", default=None)
    args = ap.parse_args()

    with open(args.eval_set, encoding="utf-8") as fh:
        payload = json.load(fh)
    examples, meta = payload["examples"], payload.get("meta", {})
    logger.info("loaded %d eval examples", len(examples))

    backends = RetrievalBackends(args.index_path, args.candidate_k)
    meta.setdefault("n_corpus_chunks", len(backends.docs))

    configs = backends.all_configs()
    if args.configs:
        configs = {k: v for k, v in configs.items() if k in args.configs}

    results = {
        name: run_config(name, fn, examples, max(K_VALUES))
        for name, fn in configs.items()
    }

    os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as fh:
        json.dump({"meta": meta, "results": results}, fh, indent=2)

    report = format_report(results, meta)
    with open(args.output_md, "w", encoding="utf-8") as fh:
        fh.write(report)

    print("\n" + report)
    logger.info("wrote %s and %s", args.output_json, args.output_md)


if __name__ == "__main__":
    main()
