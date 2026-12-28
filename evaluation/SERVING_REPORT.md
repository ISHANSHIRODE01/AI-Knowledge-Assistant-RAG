# Serving benchmark v1

The frozen corpus contains 19 passages: three original demo notes and 16 curated paper notes linked to eight source papers. Paper notes are summaries of the referenced work. Each indexed passage is presented exactly as supplied to generation.

The 48 queries include 12 terminology questions, 12 paraphrases, eight comparisons and eight unanswerable questions. Eight exact titles form a separate retrieval-only slice. Passage judgments were assigned individually during corpus construction and did not receive independent human review.

## Retrieval results

Recall and nDCG are macro-averaged over the 32 answerable non-title queries. Comparison questions label both supporting passages.

| Mode | Recall@1 | Recall@6 | nDCG@6 | Exact-title Recall@6 | Exact-title nDCG@6 | p95 retrieval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dense | 0.656 | 0.984 | 0.865 | 0.938 | 0.952 | 13 ms |
| hybrid | 0.750 | 1.000 | 0.928 | 1.000 | 1.000 | 14 ms |
| reranked | 0.797 | 1.000 | 0.958 | 1.000 | 1.000 | 446 ms |

Hybrid recovered every labeled passage in the six-passage context on this fixture. Reranking improved the order of results. The Render Free deployment uses hybrid search because loading the cross-encoder was unreliable within its memory limit. Keep FAISS for this corpus. The 19-passage fixture cannot establish a scaling threshold.

## Live answer results

Groq responses were measured locally through the same streaming pipeline as the
hosted API using GPT-OSS 120B with low reasoning effort and a 512-token output
budget. Retrieval latency in the first table comes from a separate retrieval-only
run. The latency below includes retrieval, provider round trips and any rate
limit retries. It starts at the pipeline boundary and excludes browser and Render
cold starts.

| Mode | Completed streams | Correct answer/abstain disposition | Gold passage precision | Spot-checked claims supported | p95 first model token | p95 first displayed claim |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dense | 39/40 | 39/40 | 38/45 | 5/6 | 9.47 s | 9.51 s |
| hybrid | 32/40 | 32/40 | 40/48 | 7/7 | 9.79 s | 9.84 s |
| reranked | Daily quota blocked generation | n/a | n/a | n/a | n/a | n/a |

Groq returned HTTP 429 and reported 100 of 100 daily requests used. Dense
completed seven of eight unanswerable requests and abstained on all seven.
Hybrid hit the daily limit before its eight unanswerable cases. The disposition
score counts provider failures against the 40 attempts. The latency percentiles
use completed streams. The hosted hybrid path also passed a separate browser
check for a cross-paper answer and an explicit abstention before quota exhaustion.

Gold passage precision counts overlap with the query's labeled evidence.
The claim spot-check separately examined the cited excerpts for four fixed question
IDs per mode: `terminology-01`, `paraphrase-02`, `comparison-01` and
`comparison-06`. One dense claim compared BEIR with HumanEval but cited the
Codex pass-rate passage for HumanEval's functional-correctness definition. The
definition is in a different passage. This is an example of a valid identifier
with insufficient supporting text.

## Reproduction

Run `python -m evaluation.run_serving_eval` from the repository root with a Groq key and the reranker enabled. Add `--retrieval-only` to run offline with cached models.
To fit provider quotas, use `--max-generation-requests 30` and add `--resume`
on subsequent runs using the same output file. The runner retains completed
cases and reattempts failed ones. The runner emits per-question answers, passage IDs, errors, timing, mode summaries, and SHA-256 fixture hashes to `evaluation/results/serving-eval.json`.

- Corpus SHA-256: `3369c14854c7c466ea560d3d554600356f2ebaec5e778e7c3cdb69eb82b815b7`
- Questions SHA-256: `a4cd61e00bf6944f01d2eb95c8c345911a3a1216cce677301c9170f64a419f7b`
- Models: `sentence-transformers/all-MiniLM-L6-v2`, MS MARCO MiniLM-L6 cross-encoder, `openai/gpt-oss-120b`
- Retrieval candidates: 40 per branch; reranking shortlist: 20; context: 6 passages.

These measurements characterize a small, single-turn showcase on a deliberately bounded corpus. They do not measure corpus-scale search, independent entailment accuracy, or production traffic.
