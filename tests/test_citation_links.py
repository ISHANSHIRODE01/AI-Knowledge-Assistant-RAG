from langchain_core.documents import Document

from backend.app.services.citation_service import passage_evidence


def test_arxiv_citation_has_versioned_abstract_and_pdf():
    doc = Document(page_content="Indexed evidence", metadata={"source": "arxiv:2004.04906v3"})
    evidence = passage_evidence(doc)
    assert evidence["pdf_url"] == "https://arxiv.org/pdf/2004.04906v3"
    assert evidence["url"] == "https://arxiv.org/abs/2004.04906v3"


def test_non_paper_evidence_has_no_pdf_link():
    doc = Document(page_content="A standalone note", metadata={"source": "Demo corpus v1"})
    assert passage_evidence(doc)["pdf_url"] is None
