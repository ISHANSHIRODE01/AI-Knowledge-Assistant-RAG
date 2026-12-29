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


def test_acl_fulltext_links_to_physical_pdf_page():
    from backend.app.services.citation_service import paper_links

    doc = Document(page_content="The evaluation used held-out questions.", metadata={
        "source": "acl:2024.eacl-demo.16", "page": 2, "section": "3 Evaluation Strategies",
        "license": "CC BY 4.0", "authors": "Shahul Es et al.",
    })
    evidence = passage_evidence(doc)
    assert evidence["page"] == 3 and evidence["section"] == "3 Evaluation Strategies"
    assert evidence["pdf_url"] == "https://aclanthology.org/2024.eacl-demo.16.pdf#page=3"
    assert evidence["url"] == "https://aclanthology.org/2024.eacl-demo.16/"
    assert paper_links(doc)["pdf_url"] == "https://aclanthology.org/2024.eacl-demo.16.pdf"
    assert evidence["license"] == "CC BY 4.0" and evidence["authors"]


def test_acl_source_url_is_derived_only_from_valid_publisher_id():
    doc = Document(page_content="Evidence", metadata={"source": "acl:2024.eacl-demo.16/../other"})
    assert passage_evidence(doc)["pdf_url"] is None
