"""Stable passage identities and the evidence returned with accepted claims."""
import json
import re
from hashlib import sha256

from langchain_core.documents import Document

ARXIV_ID = r"(?:\d{4}\.\d{4,5}|[a-zA-Z][\w.-]*/\d{7})(?:v\d+)?"
ARXIV_SOURCE = re.compile(
    rf"(?:arxiv:\s*|https?://(?:www\.)?arxiv\.org/(?:abs|pdf)/)({ARXIV_ID})(?:\.pdf)?/?",
    re.IGNORECASE,
)
ACL_ID = r"20(?:1[6-9]|[2-9]\d)\.(?:acl|eacl|naacl|emnlp)-(?:main|long|short|demo)\.\d+"
ACL_SOURCE = re.compile(rf"acl:({ACL_ID})")
PASSAGE_MARKER = re.compile(r"\[(P-[0-9a-f]{12})\]")


def arxiv_id(doc: Document) -> str | None:
    for field in ("source", "entry_id"):
        match = ARXIV_SOURCE.fullmatch(str(doc.metadata.get(field, "")).strip())
        if match:
            return match[1]
    return None


def acl_id(doc: Document) -> str | None:
    match = ACL_SOURCE.fullmatch(str(doc.metadata.get("source", "")))
    return match[1] if match else None


def document_key(doc: Document) -> str:
    metadata = doc.metadata
    if identifier := arxiv_id(doc):
        return "arxiv:" + re.sub(r"v\d+$", "", identifier, flags=re.IGNORECASE)
    if identifier := acl_id(doc):
        return "acl:" + identifier
    if metadata.get("doc_id"):
        return str(metadata["doc_id"])
    return json.dumps([metadata.get("source"), metadata.get("title")])


def passage_id(doc: Document) -> str:
    parts = [document_key(doc), arxiv_id(doc), doc.metadata.get("page"), doc.page_content]
    digest = sha256(json.dumps(parts, ensure_ascii=False).encode("utf-8")).hexdigest()
    return f"P-{digest[:12]}"


def paper_links(doc: Document) -> dict:
    if identifier := acl_id(doc):
        base = f"https://aclanthology.org/{identifier}"
        return {"url": base + "/", "pdf_url": base + ".pdf"}
    identifier = arxiv_id(doc)
    return {
        "url": f"https://arxiv.org/abs/{identifier}" if identifier else None,
        "pdf_url": f"https://arxiv.org/pdf/{identifier}" if identifier else None,
    }


def passage_evidence(doc: Document) -> dict:
    metadata = doc.metadata
    identifier = arxiv_id(doc)
    page = metadata.get("page")
    page = page + 1 if isinstance(page, int) and not isinstance(page, bool) and page >= 0 else None
    links = paper_links(doc)
    if page and links["pdf_url"]:
        links["pdf_url"] += f"#page={page}"
    return {
        "id": passage_id(doc),
        "title": metadata.get("title") or "Untitled document",
        "source": metadata.get("source") or (f"arxiv:{identifier}" if identifier else "Unknown source"),
        **links,
        "page": page,
        "section": metadata.get("section"),
        "license": metadata.get("license"),
        "authors": metadata.get("authors") if metadata.get("license") else None,
        "snippet": doc.page_content,
        "evidence_type": metadata.get("evidence_type"),
    }
