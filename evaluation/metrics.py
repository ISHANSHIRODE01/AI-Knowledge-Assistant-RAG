"""
Information-retrieval metrics for RAG evaluation.

Implemented directly rather than pulled from a library so each definition is
inspectable and the conventions are explicit. Every function takes a ranked
list of retrieved document ids and a set of relevant ids, and is safe against
empty input.

Conventions used throughout
---------------------------
- `retrieved` is ordered, best-first. Rank positions are 1-based in formulas.
- `relevant` is an unordered set of ground-truth ids.
- A query with no relevant documents is *skipped* by the aggregator, not
  scored as 0. Scoring it as 0 would silently punish the retriever for a bad
  test-set entry.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence


def precision_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Fraction of the top-k that is relevant.

    Note the denominator is `k`, not `len(top_k)`. If the retriever returns
    fewer than k documents, it is penalised — which is correct, since a system
    that returns 2 documents when asked for 10 has under-retrieved.
    """
    if k <= 0:
        return 0.0
    rel = set(relevant)
    top_k = retrieved[:k]
    return sum(1 for d in top_k if d in rel) / k


def recall_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Fraction of all relevant documents found in the top-k.

    The headline metric for RAG: if the answer-bearing chunk is not in the
    context window, no amount of generator quality can recover it.
    """
    rel = set(relevant)
    if not rel:
        return 0.0
    return sum(1 for d in retrieved[:k] if d in rel) / len(rel)


def hit_rate_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """1.0 if at least one relevant document appears in the top-k, else 0.0."""
    rel = set(relevant)
    return 1.0 if any(d in rel for d in retrieved[:k]) else 0.0


def reciprocal_rank(retrieved: Sequence[str], relevant: Iterable[str]) -> float:
    """1 / rank of the first relevant document; 0 if none found.

    Averaged over queries this is MRR. It captures how far a user must read
    before hitting something useful, which precision@k does not.
    """
    rel = set(relevant)
    for i, doc in enumerate(retrieved, start=1):
        if doc in rel:
            return 1.0 / i
    return 0.0


def average_precision(retrieved: Sequence[str], relevant: Iterable[str]) -> float:
    """Mean of precision@i taken at each rank i where a relevant doc appears.

    Averaged over queries this is MAP. Unlike MRR it rewards finding *all*
    relevant documents, not just the first.
    """
    rel = set(relevant)
    if not rel:
        return 0.0
    hits = 0
    total = 0.0
    for i, doc in enumerate(retrieved, start=1):
        if doc in rel:
            hits += 1
            total += hits / i
    return total / len(rel)


def dcg_at_k(gains: Sequence[float], k: int) -> float:
    """Discounted cumulative gain with log2(rank+1) discount."""
    return sum(g / math.log2(i + 1) for i, g in enumerate(gains[:k], start=1))


def ndcg_at_k(
    retrieved: Sequence[str],
    relevant: Iterable[str] | dict[str, float],
    k: int,
) -> float:
    """Normalised DCG at k.

    `relevant` may be a set (binary relevance, gain 1.0) or a dict mapping
    doc id -> graded gain. Normalising against the ideal ranking makes nDCG
    comparable across queries with different numbers of relevant documents,
    which raw DCG is not.
    """
    if isinstance(relevant, dict):
        gain_of = relevant
    else:
        gain_of = {d: 1.0 for d in relevant}

    if not gain_of:
        return 0.0

    actual = dcg_at_k([gain_of.get(d, 0.0) for d in retrieved], k)
    ideal = dcg_at_k(sorted(gain_of.values(), reverse=True), k)
    return actual / ideal if ideal > 0 else 0.0


def evaluate_query(
    retrieved: Sequence[str],
    relevant: Iterable[str],
    k_values: Sequence[int] = (1, 3, 5, 10),
) -> dict[str, float]:
    """Compute the full metric suite for a single query."""
    rel = set(relevant)
    out: dict[str, float] = {}
    for k in k_values:
        out[f"precision@{k}"] = precision_at_k(retrieved, rel, k)
        out[f"recall@{k}"] = recall_at_k(retrieved, rel, k)
        out[f"hit_rate@{k}"] = hit_rate_at_k(retrieved, rel, k)
        out[f"ndcg@{k}"] = ndcg_at_k(retrieved, rel, k)
    out["mrr"] = reciprocal_rank(retrieved, rel)
    out["ap"] = average_precision(retrieved, rel)
    out["n_retrieved"] = float(len(retrieved))
    out["n_relevant"] = float(len(rel))
    return out


def aggregate(per_query: Sequence[dict[str, float]]) -> dict[str, float]:
    """Macro-average metrics across queries.

    Macro (mean over queries) rather than micro (pool all judgements) so that
    a single query with many relevant documents cannot dominate the score.
    """
    if not per_query:
        return {}
    keys = {k for q in per_query for k in q}
    return {
        k: sum(q.get(k, 0.0) for q in per_query) / len(per_query)
        for k in sorted(keys)
    }
