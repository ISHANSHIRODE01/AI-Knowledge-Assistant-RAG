"""
Fetch a paper corpus from the live arXiv API.

Why this replaces the previous approach
---------------------------------------
The old pipeline was `download_arxiv.py` -> `extract_ai_papers.py` ->
`prepare_documents.py`. Two of those files were **empty (0 bytes)** and the
other two hardcoded absolute Windows paths
(`C:\\Personal Projects\\Dataset\\...`), so no one but the original author could
build a corpus, and even they could not — the first step did not exist. The
implied input was the 4.5 GB Kaggle `arxiv-metadata-oai-snapshot.json`, which
requires a manual download and a Kaggle account.

This script talks to the public arXiv Atom API instead: no account, no API key,
no bulk download, and it runs in under a minute. That makes the whole retrieval
evaluation reproducible by a reader, which is the only reason the numbers in
the report mean anything.

Usage
-----
    python scripts/fetch_arxiv.py --per-category 200
    python scripts/fetch_arxiv.py --categories cs.CL cs.CV --per-category 50
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

ARXIV_ENDPOINT = "https://export.arxiv.org/api/query"
ATOM = "{http://www.w3.org/2005/Atom}"

DEFAULT_CATEGORIES = ("cs.AI", "cs.LG", "cs.CL", "cs.CV")

# arXiv asks for a 3s delay between calls and a descriptive User-Agent.
# Honouring it is not optional politeness; hammering the endpoint gets you
# rate-limited and the corpus build then fails halfway through.
REQUEST_DELAY_S = 3.0
PAGE_SIZE = 100
USER_AGENT = "AI-Knowledge-Assistant-RAG/1.0 (retrieval eval corpus builder)"


def _normalise_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _fetch_page(category: str, start: int, size: int) -> str:
    params = urllib.parse.urlencode(
        {
            "search_query": f"cat:{category}",
            "start": start,
            "max_results": size,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
    )
    req = urllib.request.Request(
        f"{ARXIV_ENDPOINT}?{params}", headers={"User-Agent": USER_AGENT}
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read().decode("utf-8")


def _parse_entries(xml_text: str, category: str) -> list[dict]:
    root = ET.fromstring(xml_text)
    out = []
    for entry in root.findall(f"{ATOM}entry"):
        raw_id = (entry.findtext(f"{ATOM}id") or "").strip()
        arxiv_id = urllib.parse.urlsplit(raw_id).path.removeprefix("/abs/") if raw_id else ""
        title = _normalise_ws(entry.findtext(f"{ATOM}title") or "")
        abstract = _normalise_ws(entry.findtext(f"{ATOM}summary") or "")

        # An abstract shorter than this is usually a withdrawal notice or a
        # parse artefact, and it would pollute the eval set with a chunk that
        # nothing can meaningfully retrieve.
        if not arxiv_id or not title or len(abstract) < 200:
            continue

        authors = [
            _normalise_ws(a.findtext(f"{ATOM}name") or "")
            for a in entry.findall(f"{ATOM}author")
        ]
        cats = [
            c.attrib.get("term", "")
            for c in entry.findall("{http://arxiv.org/schemas/atom}category")
        ]

        out.append(
            {
                "id": arxiv_id,
                "title": title,
                "abstract": abstract,
                "authors": ", ".join(a for a in authors if a),
                "categories": " ".join(c for c in cats if c) or category,
                "published": (entry.findtext(f"{ATOM}published") or "").strip(),
                "primary_category": category,
            }
        )
    return out


def fetch_category(category: str, target: int) -> list[dict]:
    collected: list[dict] = []
    start = 0
    while len(collected) < target:
        size = min(PAGE_SIZE, target - len(collected))
        try:
            xml_text = _fetch_page(category, start, size)
        except (urllib.error.URLError, TimeoutError) as exc:
            logger.warning("%s: request failed at start=%d (%s); stopping", category, start, exc)
            time.sleep(REQUEST_DELAY_S)
            break

        batch = _parse_entries(xml_text, category)
        time.sleep(REQUEST_DELAY_S)
        if not batch:
            logger.info("%s: no more entries at start=%d", category, start)
            break

        collected.extend(batch)
        start += size
        logger.info("%s: %d/%d", category, len(collected), target)

    return collected[:target]


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch an arXiv corpus via the public API")
    ap.add_argument("--categories", nargs="*", default=list(DEFAULT_CATEGORIES))
    ap.add_argument("--per-category", type=int, default=200)
    ap.add_argument("--min-papers", type=int, default=1, help="Fail if fewer unique papers were collected")
    ap.add_argument("--output", default="data/raw/arxiv_papers.json")
    args = ap.parse_args()

    papers: list[dict] = []
    seen: set[str] = set()
    for cat in args.categories:
        for paper in fetch_category(cat, args.per_category):
            # Papers are cross-listed, so the same id shows up under several
            # categories. Deduplicate or the eval set gets duplicate documents
            # that are each other's correct answer.
            key = re.sub(r"v\d+$", "", paper["id"])
            if key not in seen:
                seen.add(key)
                papers.append(paper)

    if len(papers) < args.min_papers:
        raise SystemExit(f"Fetched {len(papers)} unique papers, below the required {args.min_papers}.")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(papers, fh, indent=2, ensure_ascii=False)

    logger.info(
        "wrote %d unique papers (%d categories) to %s",
        len(papers),
        len(args.categories),
        args.output,
    )


if __name__ == "__main__":
    main()
