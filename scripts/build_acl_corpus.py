"""Extract the licensed ACL snapshot with source hashes and physical PDF pages."""
import argparse
import hashlib
import io
import json
import re
import time
from pathlib import Path
from urllib.request import Request, urlopen

from pypdf import PdfReader

from backend.app.services.citation_service import ACL_ID

MAX_PDF_BYTES = 24 * 1024 * 1024
SECTION = re.compile(r"(?:\d{1,2}(?:\.\d{1,2})*\s+|[A-F](?:\.\d{1,2})*\s+)([A-Z][^\n]{2,70})$")
HEADING = re.compile(r"(?:Abstract|Introduction|References|Acknowledgments|Acknowledgements|Limitations|Conclusion|Conclusions|Appendix(?: [A-F])?)$", re.I)


def sections(text, current):
    if not text:
        return
    lines = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.isdecimal():
            continue
        heading = SECTION.fullmatch(line)
        if HEADING.fullmatch(line) or (heading and line[-1] not in ".;,"):
            if lines:
                yield current, " ".join(lines)
                lines.clear()
            current = line
        lines.append(line)
    if lines:
        yield current, " ".join(lines)


def read_pdf(item, directory, download):
    identifier = item["id"]
    if not re.fullmatch(ACL_ID, identifier) or item["license"] != "CC BY 4.0":
        raise ValueError(f"Unapproved publisher, edition or license: {identifier}")
    path = directory / f"{identifier}.pdf"
    if path.exists():
        data = path.read_bytes()
    elif download:
        request = Request(f"https://aclanthology.org/{identifier}.pdf",
                          headers={"User-Agent": "AI-Knowledge-Assistant-RAG/1.0 (licensed corpus)"})
        with urlopen(request, timeout=40) as response:
            data = response.read(MAX_PDF_BYTES + 1)
        time.sleep(1)
    else:
        raise FileNotFoundError(path)
    if len(data) > MAX_PDF_BYTES or not data.startswith(b"%PDF-"):
        raise ValueError(f"Invalid PDF: {identifier}")
    if hashlib.sha256(data).hexdigest() != item["sha256"]:
        raise ValueError(f"PDF hash mismatch: {identifier}")
    if not path.exists():
        path.write_bytes(data)
    return PdfReader(io.BytesIO(data))


def extract(manifest, directory, download):
    abstracts, fulltext = [], []
    for item in manifest:
        identifier = item["id"]
        reader = read_pdf(item, directory, download)
        prefix, separator, _ = item["title"].partition(":")
        aliases = [prefix] if separator and len(prefix) <= 24 else []
        aliases.extend(item.get("aliases", []))
        attributes = {"source": f"acl:{identifier}", "title": item["title"],
                      "authors": ", ".join(item["authors"]), "license": item["license"], "aliases": aliases}
        abstracts.append({"id": f"acl-abstract-{identifier}",
                          "text": f"{item['title']}\n\nAbstract: {item['abstract']}",
                          "metadata": {**attributes, "evidence_type": "ACL abstract"}})
        current = None
        beginning = len(fulltext)
        for page, pdf_page in enumerate(reader.pages):
            for part, (current, text) in enumerate(sections(pdf_page.extract_text(), current)):
                if len(text) >= 80 and (current or "").casefold() != "references":
                    fulltext.append({"id": f"acl-{identifier}-p{page + 1}-{part}", "text": text,
                                     "metadata": {**attributes, "page": page, "section": current,
                                                  "evidence_type": "licensed full text"}})
        if len(fulltext) == beginning:
            raise ValueError(f"No indexable text in {identifier}")
    return abstracts, fulltext


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("fixtures/acl-fulltext-manifest-v1.json"))
    parser.add_argument("--cache", type=Path, default=Path("data/acl-pdfs"))
    parser.add_argument("--download", action="store_true", help="Download missing, hash-pinned PDFs")
    parser.add_argument("--output-dir", type=Path, default=Path("fixtures"))
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    args.cache.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    abstracts, fulltext = extract(manifest, args.cache, args.download)
    for name, records in (("acl-abstracts-v1.json", abstracts), ("acl-fulltext-v1.json", fulltext)):
        (args.output_dir / name).write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Extracted {len(abstracts)} abstracts and {len(fulltext)} page sections.")
