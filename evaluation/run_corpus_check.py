"""Measure hybrid retrieval on the expanded showcase without calling Groq."""
import argparse
import json
from math import ceil
from collections.abc import Sequence
from pathlib import Path
from statistics import mean
from time import perf_counter

from backend.app.core.config import settings
from backend.app.rag.retriever import DocumentRetriever
from backend.app.services.citation_service import document_key, passage_id
from backend.app.vector_store.faiss_store import FAISSIndexStore
from evaluation.metrics import ndcg_at_k, recall_at_k

QUESTIONS = Path(__file__).with_name("research-questions-v1.json")


def run(index: str, recent: Sequence[str]) -> dict:
    store = FAISSIndexStore()
    store.load_index(index)
    retriever = DocumentRetriever(store)
    docs = list(store.vector_store.docstore._dict.values())
    gold = {doc.metadata["benchmark_passage"]: doc for doc in docs if "benchmark_passage" in doc.metadata}
    questions = [query for query in json.loads(QUESTIONS.read_text(encoding="utf-8"))
                 if query["slice"] not in {"exact_title", "unanswerable"}]
    k = settings.MAX_CONTEXT_CHUNKS
    retriever.retrieve(questions[0]["question"], mode="hybrid")
    metrics = []
    latency_ms = []
    for query in questions:
        relevant = [gold[label] for label in query["supporting_passages"]]
        expected = {passage_id(doc) for doc in relevant}
        papers = {document_key(doc) for doc in relevant}
        start = perf_counter()
        hits = retriever.retrieve(query["question"], mode="hybrid")
        latency_ms.append((perf_counter() - start) * 1000)
        ids = [passage_id(doc) for doc in hits]
        metrics.append((recall_at_k(ids, expected, k), ndcg_at_k(ids, expected, k),
                        len({document_key(doc) for doc in hits} & papers) / len(papers)))
    recent_hits = {}
    for identifier in recent:
        key = f"arxiv:{identifier}"
        title = next(doc.metadata["title"] for doc in docs if document_key(doc) == key)
        recent_hits[identifier] = any(document_key(doc) == key
                                      for doc in retriever.retrieve(title, mode="hybrid"))
    recall, ndcg, paper_recall = map(mean, zip(*metrics))
    return {
        "questions": len(questions), "indexed_passages": len(docs), "context_k": k,
        "passage_recall": recall, "passage_ndcg": ndcg, "paper_recall": paper_recall,
        "p95_retrieval_ms": sorted(latency_ms)[ceil(0.95 * len(latency_ms)) - 1],
        "recent_title_hits": recent_hits,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True)
    parser.add_argument("--recent", nargs="*", default=["2612.45391", "2612.44512", "2612.43588"])
    args = parser.parse_args()
    # Reranking is outside this hybrid-only measurement. Avoid loading the model.
    settings.ENABLE_RERANKER = False
    results = run(args.index, args.recent)
    print(json.dumps(results, indent=2))
    if not all(results["recent_title_hits"].values()):
        raise SystemExit("A recent paper was missing from the retrieved context")
