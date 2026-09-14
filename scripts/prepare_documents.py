"""
Turn raw arXiv records into unified text documents ready for chunking.

Previously this file hardcoded a Windows path
(`C:\\Personal Projects\\Dataset\\...`) so it only ran on one machine.  The
paths are now CLI arguments with sensible defaults relative to the repo root.

The output shape is the one `build_vector_db.py` expects:
    [{ "id": ..., "text": ..., "metadata": {title, authors, categories, source} }]
"""

from __future__ import annotations

import argparse
import json
import logging
import os

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def prepare(source: str, dest: str) -> int:
    if not os.path.exists(source):
        raise SystemExit(f"{source} not found. Run scripts/fetch_arxiv.py first.")

    with open(source, encoding="utf-8") as fh:
        papers = json.load(fh)

    documents = []
    for paper in papers:
        title = (paper.get("title") or "").strip()
        abstract = (paper.get("abstract") or "").strip()
        if not (title and abstract):
            continue

        # Concatenate title + authors + abstract so a title-only query can hit
        # via the title token, and paraphrased content queries can hit via the
        # abstract. Keeping "Title:" / "Abstract:" markers helps a reader
        # inspect a retrieved chunk without going back to the source JSON.
        text = (
            f"Title: {title}\n\n"
            f"Authors: {paper.get('authors', '')}\n\n"
            f"Abstract: {abstract}"
        )

        arxiv_id = paper.get("id", "")
        documents.append(
            {
                "id": arxiv_id,
                "text": text,
                "metadata": {
                    "title": title,
                    "authors": paper.get("authors", ""),
                    "categories": paper.get("categories", ""),
                    "source": f"arxiv:{arxiv_id}" if arxiv_id else "arxiv",
                },
            }
        )

    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    with open(dest, "w", encoding="utf-8") as fh:
        json.dump(documents, fh, indent=2, ensure_ascii=False)

    logger.info("prepared %d documents -> %s", len(documents), dest)
    return len(documents)


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare arXiv records for chunking")
    ap.add_argument("--source", default="data/raw/arxiv_papers.json")
    ap.add_argument("--output", default="data/processed/arxiv_ai_documents.json")
    args = ap.parse_args()
    prepare(args.source, args.output)


if __name__ == "__main__":
    main()
