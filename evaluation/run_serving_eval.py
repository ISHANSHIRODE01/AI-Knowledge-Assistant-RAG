"""Evaluate frozen research questions using the same retriever and SSE pipeline as the API."""
import argparse
import asyncio
import hashlib
import json
import math
import platform
from importlib.metadata import version
from pathlib import Path
from random import Random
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


class ProviderPaused(RuntimeError):
    pass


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
    if final and final.get("code") == "rate_limited" and (final.get("retry_after") or 0) > 60:
        raise ProviderPaused(f"Groq requested a delay of {final['retry_after']} seconds")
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
        metrics = {
            "questions": len(selection),
            "p95_retrieval_ms": percentile95([row["retrieval_ms"] for row in selection if "retrieval_ms" in row]),
        }
        for k in (1, settings.MAX_CONTEXT_CHUNKS):
            if labeled:
                metrics[f"recall@{k}"] = mean(recall_at_k(row["retrieved"], set(row["gold_ids"]), k) for row in labeled)
                metrics[f"ndcg@{k}"] = mean(ndcg_at_k(row["retrieved"], set(row["gold_ids"]), k) for row in labeled)
        generated = [row for row in selection if "abstained" in row]
        metrics["generation_errors"] = sum("error" in row for row in selection)
        metrics["generated"] = len(generated)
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
    if args.resume:
        previous = json.loads(args.output.read_text(encoding="utf-8"))
        comparable = ("corpus_sha256", "questions_sha256", "package_versions", "model",
                      "embedding_model", "context_k", "candidate_k", "rerank_candidates")
        if any(previous.get(key) != report[key] for key in comparable):
            raise ValueError("Saved results use a different dataset or configuration")
        report["modes"] = previous["modes"]
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def checkpoint():
        pending = args.output.with_suffix(".pending")
        pending.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        pending.replace(args.output)

    attempted = 0
    order = questions.copy()
    Random(48).shuffle(order)
    for mode in args.modes:
        saved = report["modes"].get(mode, {}).get("queries", [])
        rows = {row["id"]: row for row in saved}
        retriever.retrieve(questions[0]["question"], mode=mode)
        consecutive_errors = 0
        for query in order:
            existing = rows.get(query["id"], {})
            generate = pipeline is not None and query["slice"] != "exact_title"
            if existing and (not generate or "abstained" in existing):
                continue
            gold = [gold_ids[label] for label in query["supporting_passages"]]
            started = perf_counter()
            docs = retriever.retrieve(query["question"], mode=mode)
            retrieval_ms = (perf_counter() - started) * 1000
            row = {**query, "gold_ids": gold, "retrieved": [passage_id(doc) for doc in docs],
                   "retrieval_ms": retrieval_ms}
            if "error" in existing:
                row["prior_errors"] = [*existing.get("prior_errors", []), existing["error"]]
            paused = False
            if generate:
                if args.max_generation_requests is not None and attempted >= args.max_generation_requests:
                    print("Request budget reached. Saved completed cases; rerun with --resume.")
                    return
                attempted += 1
                try:
                    row.update(await stream_answer(pipeline, query["question"], mode))
                    consecutive_errors = 0
                except ProviderPaused as exc:
                    row["error"] = str(exc)
                    paused = True
                except RuntimeError as exc:
                    row["error"] = str(exc)
                    consecutive_errors += 1
            rows[query["id"]] = row
            ordered_rows = [rows[item["id"]] for item in questions if item["id"] in rows]
            report["modes"][mode] = {"summary": summarize(ordered_rows), "queries": ordered_rows}
            checkpoint()
            if paused:
                raise SystemExit("Provider quota exhausted. Saved progress; resume after quota recovers.")
            if consecutive_errors >= 3:
                raise SystemExit("Three consecutive generation errors. Saved progress; resume after checking Groq.")
            if generate and args.gap_seconds:
                await asyncio.sleep(args.gap_seconds)
        print(mode, json.dumps(report["modes"][mode]["summary"]["showcase"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Reuse completed cases from the output file")
    parser.add_argument("--max-generation-requests", type=int, help="Limit new Groq calls during this run")
    parser.add_argument("--gap-seconds", type=float, default=7, help="Pause between provider calls, outside latency measurement")
    parser.add_argument("--output", type=Path, default=ROOT / "evaluation/results/serving-eval.json")
    asyncio.run(run(parser.parse_args()))
