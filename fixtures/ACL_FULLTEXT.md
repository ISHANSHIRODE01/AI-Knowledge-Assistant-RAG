# Licensed full-text corpus v1

The showcase adds 25 ACL Anthology papers on passage retrieval, reranking,
retrieval-augmented generation, and evaluation. Each paper's title, authors,
publisher identifier, abstract, license and original PDF hash are recorded in
[the manifest](acl-fulltext-manifest-v1.json). The source PDFs stay with the
publisher. The index contains extracted text from those PDFs with whitespace
normalized and recognizable reference sections omitted.

These papers are covered by the ACL's CC BY 4.0 policy for its post-2015
materials. Citation cards include attribution and link back to the publisher.
[ACL Anthology copyright policy](https://aclanthology.org/faq/copyright/)

PDF page numbers are physical, one-based page numbers. Citations open the
publisher PDF with a page fragment. Section headings are inferred from PDF text
when recognizable. Figures, complex tables, and math layouts may require
checking the original PDF.

## Offline results

| Index | Passages | Expected paper in top six | Supporting PDF passage in top six |
| --- | ---: | ---: | ---: |
| Abstracts and notes | 3,024 | 10/10 | 0/10 |
| Abstracts, notes, and licensed full text | 6,528 | 10/10 | 9/10 |

Both runs used the same hybrid search code. An unambiguous named paper can
scope retrieval to that paper. Comparisons retain cross-paper search. The
development questions were used to inspect and tune retrieval, so these
figures describe the measured slice. DRAGIN's threshold question remained
a miss at six passages. The small benchmark measures passage retrieval and
page links, while answer correctness requires its own measurement.

## Reproduce

The snapshot is committed, so the image can build without contacting the
publisher. To reproduce extraction from the original hash-pinned PDFs:

```bash
python -m scripts.build_acl_corpus --download
```

For a clean abstract-only versus full-text comparison:

```bash
python -m scripts.build_vector_db --source fixtures/arxiv-showcase-v1.json --include fixtures/acl-abstracts-v1.json --output data/acl-abstract-index
python -m scripts.build_vector_db --source fixtures/arxiv-showcase-v1.json --include fixtures/acl-abstracts-v1.json --include fixtures/acl-fulltext-v1.json --output data/acl-fulltext-index
python -m evaluation.run_fulltext_eval --abstract-index data/acl-abstract-index --fulltext-index data/acl-fulltext-index
```

Both indexes include the same ACL abstracts and existing arXiv corpus. The
[10 questions](../evaluation/fulltext-questions-v1.json) have manually selected
supporting paper IDs, physical pages, text anchors, and reference answers. The
runner measures whether one of the top six passages contains the labeled
evidence. It makes zero Groq requests.

Full-text fixture SHA-256: `28c109748c8e122cf07242e150b2ba64073f604058dc0ac04f7c499cde0efc69`.
