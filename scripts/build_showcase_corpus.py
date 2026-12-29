"""Freeze an arXiv metadata snapshot while retaining the original benchmark notes."""
import argparse
import json
import re
from pathlib import Path

from backend.app.services.citation_service import ARXIV_ID

ROOT = Path(__file__).resolve().parents[1]


def build_snapshot(sources: list[Path], output: Path, minimum: int) -> int:
    records = json.loads((ROOT / "fixtures/research-corpus-v1.json").read_text(encoding="utf-8"))
    abstracts = {}
    for source in sources:
        for paper in json.loads(source.read_text(encoding="utf-8")):
            identifier = paper["id"]
            if not re.fullmatch(ARXIV_ID, identifier):
                raise ValueError(f"Invalid arXiv ID: {identifier}")
            base = re.sub(r"v\d+$", "", identifier)
            version = int(identifier.rpartition("v")[2]) if re.search(r"v\d+$", identifier) else 0
            previous = abstracts.get(base)
            if previous is None or version > previous[0]:
                abstracts[base] = (version, paper)
    if len(abstracts) < minimum:
        raise ValueError(f"Expected at least {minimum} abstracts, found {len(abstracts)}")

    for _, paper in sorted(abstracts.values(), key=lambda item: (item[1]["published"], item[1]["id"]), reverse=True):
        records.append({
            "id": f"abstract-{paper['id']}",
            "text": f"{paper['title']}\n\nAbstract: {paper['abstract']}",
            "metadata": {
                "source": f"arxiv:{paper['id']}",
                "title": paper["title"],
                "authors": paper["authors"],
                "published": paper["published"],
                "categories": paper["categories"],
                "evidence_type": "arXiv abstract",
            },
        })
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return len(abstracts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "fixtures/arxiv-showcase-v1.json")
    parser.add_argument("--minimum", type=int, default=500)
    args = parser.parse_args()
    print(f"Frozen abstracts: {build_snapshot(args.sources, args.output, args.minimum)}")
