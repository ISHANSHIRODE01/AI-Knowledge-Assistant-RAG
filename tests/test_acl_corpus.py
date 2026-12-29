import hashlib

import pytest
from pypdf import PdfWriter

from scripts.build_acl_corpus import read_pdf, sections


def test_sections_preserve_page_context_when_numbered_heading_is_missing():
    first = list(sections("3.2 Evaluation\nWe use a held-out split.\n150", None))
    second = list(sections("We average three runs.\n4 Limitations\nOnly English data was used.", first[-1][0]))
    assert first == [("3.2 Evaluation", "3.2 Evaluation We use a held-out split.")]
    assert second == [("3.2 Evaluation", "We average three runs."),
                      ("4 Limitations", "4 Limitations Only English data was used.")]


def test_only_hash_pinned_licensed_pdfs_are_read(tmp_path):
    identifier = "2024.eacl-demo.16"
    path = tmp_path / f"{identifier}.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=595, height=842)
    writer.write(path)
    item = {"id": identifier, "license": "CC BY 4.0", "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    assert len(read_pdf(item, tmp_path, download=False).pages) == 1
    with pytest.raises(ValueError, match="hash mismatch"):
        read_pdf({**item, "sha256": "0" * 64}, tmp_path, download=False)
    with pytest.raises(ValueError, match="Unapproved"):
        read_pdf({**item, "license": "unknown"}, tmp_path, download=False)
