"""Offline comparison of abstract-only and page-aware full-text retrieval."""
import argparse
import json
import re
import unicodedata
from pathlib import Path

from backend.app.core.config import settings
from backend.app.rag.retriever import DocumentRetriever
from backend.app.services.citation_service import passage_evidence
from backend.app.vector_store.faiss_store import FAISSIndexStore

QUESTIONS = Path(__file__).with_name("fulltext-questions-v1.json")


def normalized(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.findall(r"\w+", text))


def evaluate(index, questions, *, require_gold=False):
    store = FAISSIndexStore()
    store.load_index(index)
    retriever = DocumentRetriever(store)
    rows = []
    for question in questions:
        hits = list(map(passage_evidence, retriever.retrieve(question["question"], mode="hybrid")))
        source = f"acl:{question['paper_id']}"
        anchor = normalized(question["anchor"])
        if require_gold and not any(
            doc.metadata.get("source") == source and doc.metadata.get("page") == question["page"] - 1
            and anchor in normalized(doc.page_content)
            for doc in retriever.corpus_docs
        ):
            raise ValueError(f"Gold passage missing for {question['id']}")
        same_source = [hit for hit in hits if hit["source"] == source]
        same_page = [hit for hit in same_source if hit["page"] == question["page"]]
        supporting = [hit for hit in same_source if anchor in normalized(hit["snippet"])]
        rows.append({"id": question["id"], "same_paper": bool(same_source),
                     "same_page": bool(same_page), "supporting_passage": bool(supporting),
                     "page_linked_support": any(hit["page"] == question["page"] for hit in supporting),
                     "evidence": supporting, "retrieved": [{"source": hit["source"], "page": hit["page"]} for hit in hits]})
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--abstract-index", required=True)
    parser.add_argument("--fulltext-index", required=True)
    parser.add_argument("--output", type=Path, default=Path("evaluation/results/fulltext-v1.json"))
    args = parser.parse_args()
    settings.ENABLE_RERANKER = False
    queries = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    report = {}
    for label, index in (("abstracts", args.abstract_index), ("fulltext", args.fulltext_index)):
        rows = evaluate(index, queries, require_gold=label == 'fulltext')
        summary = {key: sum(row[key] for row in rows) for key in ("same_paper", "same_page", "supporting_passage", "page_linked_support")}
        report[label] = {"questions": len(queries), "summary": summary, "cases": rows}
        print(label, summary)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
