# Serving benchmark v1

The frozen corpus contains 19 passages: three original demo notes and 16 curated paper notes linked to eight source papers. Paper notes are summaries of the referenced work. Each indexed passage is presented exactly as supplied to generation.

The 48 queries include 12 terminology questions, 12 paraphrases, eight comparisons and eight unanswerable questions. Eight exact titles form a separate retrieval-only slice. Passage judgments were assigned individually during corpus construction and did not receive independent human review.

## Retrieval results

Recall and nDCG are macro-averaged over the 32 answerable non-title queries. Comparison questions label both supporting passages.

| Mode | Recall@1 | Recall@6 | nDCG@6 | Exact-title Recall@6 | Exact-title nDCG@6 |
| --- | ---: | ---: | ---: | ---: | ---: |
| dense | 0.656 | 0.984 | 0.865 | 0.938 | 0.952 |
| hybrid | 0.750 | 1.000 | 0.928 | 1.000 | 1.000 |
| reranked | 0.797 | 1.000 | 0.958 | 1.000 | 1.000 |

Hybrid recovered every labeled passage in the six-passage context on this fixture. Reranking improved the order of results. The Render Free deployment uses hybrid search because loading the cross-encoder was unreliable within its memory limit. Keep FAISS for this corpus. The 19-passage fixture cannot establish a scaling threshold.

## Reproduction

Run `python -m evaluation.run_serving_eval` from the repository root with a Groq key and the reranker enabled. Add `--retrieval-only` to run offline with cached models. The runner emits per-question answers, passage IDs, errors, timing, mode summaries, and SHA-256 fixture hashes to `evaluation/results/serving-eval.json`.

- Corpus SHA-256: `3369c14854c7c466ea560d3d554600356f2ebaec5e778e7c3cdb69eb82b815b7`
- Questions SHA-256: `a4cd61e00bf6944f01d2eb95c8c345911a3a1216cce677301c9170f64a419f7b`
- Models: `sentence-transformers/all-MiniLM-L6-v2`, MS MARCO MiniLM-L6 cross-encoder, `openai/gpt-oss-120b`
- Retrieval candidates: 40 per branch; reranking shortlist: 20; context: 6 passages.

These measurements characterize a small, single-turn showcase on a deliberately bounded corpus. They do not measure corpus-scale search, independent entailment accuracy, or production traffic.
