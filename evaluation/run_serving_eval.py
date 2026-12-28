"""Evaluate frozen research questions using the same retriever and SSE pipeline as the API."""
import argparse
import asyncio
import hashlib
import json
import math
import platform
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from time import perf_counter

from backend.app.core.config import settings
from backend.app.rag.pipeline import RAGPipeline
from backend.app.services.citation_service import passage_id
from backend.app.vector_store.faiss_store import FAISSIndexStore
from evaluation.metrics import ndcg_at_k, recall_at_k
from scripts.build_vector_db import _chunk_documents

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "fixtures/research-corpus-v1.json"
QUESTIONS = ROOT / "evaluation/research-questions-v1.json"
MODES = ("dense", "hybrid", "reranked")


def percentile95(samples):
    return sorted(samples)[math.ceil(len(samples) * 0.95) - 1] if samples else None


async def stream_answer(pipeline, question, mode):
    started = perf_counter()
    first_token = None
    first_claim = None
    final = None

    def record_token():
        nonlocal first_token
        first_token = (perf_counter() - started) * 1000

    async for frame in pipeline.answer_question_stream(question, mode=mode, on_first_token=record_token):
        data = json.loads(frame.removeprefix("data: "))
        if data.get("chunk") and first_claim is None:
            first_claim = (perf_counter() - started) * 1000
        if data.get("is_final"):
            final = data
    if not final or final.get("error"):
        raise RuntimeError((final or {}).get("error", "No terminal stream event"))
    return {
        "answer": final["final"],
        "citations": final["citations"],
        "abstained": final["abstained"],
        "first_model_token_ms": first_token,
        "first_visible_claim_ms": first_claim,
        "total_ms": (perf_counter() - started) * 1000,
    }


def summarize(rows):
    results = {}
    slices = sorted({row["slice"] for row in rows})
    home = [row for row in rows if row["slice"] != "exact_title"]
    for name, selection in [("showcase", home)] + [
        (slice_name, [row for row in rows if row["slice"] == slice_name]) for slice_name in slices
    ]:
        labeled = [row for row in selection if row["gold_ids"]]
        metrics = {"questions": len(selection)}
        for k in (1, settings.MAX_CONTEXT_CHUNKS):
            if labeled:
                metrics[f"recall@{k}"] = mean(recall_at_k(row["retrieved"], set(row["gold_ids"]), k) for row in labeled)
                metrics[f"ndcg@{k}"] = mean(ndcg_at_k(row["retrieved"], set(row["gold_ids"]), k) for row in labeled)
        generated = [row for row in selection if "abstained" in row]
        metrics["generation_errors"] = sum("error" in row for row in selection)
        if generated:
            metrics["abstention_accuracy"] = sum(row["abstained"] == (not row["gold_ids"]) for row in generated) / len(selection)
            metrics["p95_first_model_token_ms"] = percentile95([row["first_model_token_ms"] for row in generated if row["first_model_token_ms"] is not None])
            metrics["p95_first_visible_claim_ms"] = percentile95([row["first_visible_claim_ms"] for row in generated if row["first_visible_claim_ms"] is not None])
            metrics["p95_total_ms"] = percentile95([row["total_ms"] for row in generated])
            citations = [(citation["id"], set(row["gold_ids"])) for row in generated for citation in row["citations"]]
            metrics["gold_citation_precision"] = sum(identifier in gold for identifier, gold in citations) / len(citations) if citations else None
            metrics["cited_passages"] = len(citations)
        results[name] = metrics
    return results


async def run(args):
    records = json.loads(CORPUS.read_text(encoding="utf-8"))
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    chunks = _chunk_documents(records)
    gold_ids = {doc.metadata["benchmark_passage"]: passage_id(doc)
                for doc in chunks if "benchmark_passage" in doc.metadata}
    if len(gold_ids) != sum("benchmark_passage" in doc.metadata for doc in chunks):
        raise ValueError("Gold passage labels must identify exactly one chunk")

    store = FAISSIndexStore()
    store.create_from_chunks(chunks)
    # Retrieval-only runs use the same retriever without creating a Groq client.
    if args.retrieval_only:
        from backend.app.rag.retriever import DocumentRetriever
        pipeline = None
        retriever = DocumentRetriever(store)
    else:
        pipeline = RAGPipeline(store)
        retriever = pipeline.retriever

    report = {
        "corpus_sha256": hashlib.sha256(CORPUS.read_bytes()).hexdigest(),
        "questions_sha256": hashlib.sha256(QUESTIONS.read_bytes()).hexdigest(),
        "platform": platform.platform(),
        "package_versions": {package: version(package) for package in
                             ("sentence-transformers", "faiss-cpu", "langchain-groq", "transformers")},
        "model": settings.GROQ_MODEL,
        "embedding_model": settings.EMBEDDING_MODEL_NAME,
        "generation_gap_seconds": args.gap_seconds,
        "context_k": settings.MAX_CONTEXT_CHUNKS,
        "candidate_k": settings.TOP_K_RETRIEVAL,
        "rerank_candidates": settings.RERANK_CANDIDATES,
        "modes": {},
    }
    for mode in args.modes:
        rows = []
        retriever.retrieve(questions[0]["question"], mode=mode)
        for query in questions:
            gold = [gold_ids[label] for label in query["supporting_passages"]]
            docs = retriever.retrieve(query["question"], mode=mode)
            row = {**query, "gold_ids": gold, "retrieved": [passage_id(doc) for doc in docs]}
            if pipeline is not None and query["slice"] != "exact_title":
                try:
                    row.update(await stream_answer(pipeline, query["question"], mode))
                except RuntimeError as exc:
                    row["error"] = str(exc)
            rows.append(row)
            if pipeline is not None and query["slice"] != "exact_title" and args.gap_seconds:
                await asyncio.sleep(args.gap_seconds)
        report["modes"][mode] = {"summary": summarize(rows), "queries": rows}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(mode, json.dumps(report["modes"][mode]["summary"]["showcase"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--gap-seconds", type=float, default=1.5, help="Pause between provider calls, outside latency measurement")
    parser.add_argument("--output", type=Path, default=ROOT / "evaluation/results/serving-eval.json")
    asyncio.run(run(parser.parse_args()))
