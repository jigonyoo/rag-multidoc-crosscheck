# Multi-Document Cross-Check — Conflict Detection Across Sources

Answer questions over a corpus with **multiple, sometimes-conflicting**
documents by retrieving across every source, not just the top chunk — and
flagging when sources disagree instead of silently picking one.

> A naive RAG returns one top chunk and hides the fact that your sources
> disagree. In policy, compliance, and legal Q&A that hidden contradiction — an
> old policy version never fully retired, a US handbook clause that doesn't
> hold in the EU — is the expensive failure, not a low-confidence refusal.
> This project makes cross-document trust the product: every source that
> clears the confidence bar gets its claim cited, and two or more sources
> giving different answers is classified CONFLICT and routed to a human
> instead of averaged away.

Built by Jigon Yoo — data / AI-automation engineer. AI drafts the answer; the
conflict detector keeps a human in the loop exactly when sources disagree.

---

## What it does

```
  documents ──▶ chunk (sentence-level, cited ids)
                    │
        question ──▶ retrieve  (lexical TF-IDF offline  /  OpenAI embeddings in prod)
                    │            top-k chunks across the WHOLE corpus
                    ▼
                cross-check
                    │  • keep each source's best chunk that clears min_score
                    │  • extract a comparable claim value (money / % / hours / days…)
                    │  • 0 sources    → INSUFFICIENT (refuse)
                    │  • 1 source     → SINGLE_SOURCE
                    │  • values agree → CONSENSUS
                    │  • values differ→ CONFLICT  ⚠ needs human review
                    ▼
                 evaluate  (rag/evaluate.py, against a labelled question set)
                       verdict accuracy · citation coverage · conflict recall
```

The retriever, the value extractor, and the verdict logic are the parts that
carry the value — the LLM is swappable and, in offline mode, optional.

## Quickstart

```bash
# Offline — no API key, standard library only.
python ask.py "How many unused PTO days can I carry over into the next year?"
python ask.py "What is the office Wi-Fi password?"     # out of scope → refuses
python -m rag.evaluate                                  # score the pipeline

# Production semantic retrieval:
cp .env.example .env      # add OPENAI_API_KEY
python ask.py "What is the annual wellness stipend?" --mode llm
```

A CONFLICT question — two policy versions disagree, and both are surfaced with
citations instead of one being silently picked:

```
Q: How many unused PTO days can I carry over into the next year?

Verdict: CONFLICT

  [pto_policy_2023#1] 5:day        — Employees may carry over up to 5 unused PTO days into the following calendar year; any excess is forfeited on December 31.
  [pto_policy_2024#1] 8:day        — Employees may carry over up to 8 unused PTO days into the following calendar year; any excess is forfeited on December 31.

⚠ CONFLICT — sources disagree, needs human review
```

A CONSENSUS question — two sources agree, so the pipeline answers with
confidence and both citations:

```
Q: How many PTO days do full-time employees accrue annually?

Verdict: CONSENSUS

  [pto_policy_2023#0] 15:day       — Full-time employees accrue 15 PTO days per year, credited monthly.
  [pto_policy_2024#0] 15:day       — Full-time employees accrue 15 PTO days per year, credited monthly.
```

An out-of-scope question — it refuses instead of inventing an answer:

```
Q: What is the office Wi-Fi password?

I don't have enough information in the provided documents to answer that.
(refused — no confident source; top score 0.000 < threshold 0.300)
```

## The differentiator: conflict detection

Most RAG demos retrieve one chunk and answer from it. That is fine until the
corpus contains a stale document, a regional variant, or a policy that changed
mid-year — and the top chunk happens to be the wrong one. `rag/crosscheck.py`
retrieves across **every** document, keeps each source's best-supported claim,
and normalizes it to a comparable value (`"8 unused PTO days"` → `8:day`,
`"$500"` → `500:usd`, `"40%"` → `40:pct`). If two sources' values differ, the
verdict is `CONFLICT` and `needs_review` is set — the pipeline deliberately
does **not** guess a winner. Picking the highest-scoring source in a conflict
would manufacture false confidence; surfacing both citations and routing to a
human is the safer, more honest behavior.

`python -m rag.evaluate` runs a labelled 12-question set (in `eval_set.json`)
covering all four verdicts and reports:

```
verdict accuracy : 1.0  (12 questions)
citation coverage: 1.0  (non-refused questions)
conflict recall  : 1.0  (3 labelled CONFLICT questions)
```

Building the eval set is what tuned `MIN_SCORE` and the value extractor: an
early, looser threshold let an unrelated source's incidental keyword overlap
(the word "company") leak into an out-of-scope question and get miscounted as
a real source.

## Retrieval modes

| Mode | Retriever | Cross-check | Needs key |
|------|-----------|-------------|-----------|
| offline (default) | TF-IDF cosine (stdlib) | extractive claim values, cited | no |
| `--mode llm` | OpenAI embeddings | same verdict logic, semantic recall | yes |

Both sit behind one interface (`fit` / `search`), so the verdict logic and the
evaluation are identical — you measure the retriever, you don't rewrite around
it. Embeddings mainly help with paraphrases the lexical index misses.

## Project layout

```
corpus/                5 fictional, overlapping company documents (no client data)
  pto_policy_2023.md    pto_policy_2024.md      version drift  → CONFLICT + CONSENSUS
  handbook_us.md         handbook_eu.md          regional variants → CONFLICT + CONSENSUS
  benefits_overview.md                            single-source facts → SINGLE_SOURCE
rag/
  chunk.py              documents → sentence-level, citable chunks
  retrieve.py            LexicalRetriever (offline) + EmbeddingRetriever (prod), one interface
  crosscheck.py           cross-document verdicts + claim extraction + refusal  ← trust layer
  evaluate.py             verdict accuracy / citation coverage / conflict recall over a labelled set
ask.py                  CLI: ask one question, see every source's claim and the verdict
eval_set.json            labelled questions covering all four verdicts
tests/                   offline tests for corpus loading, each verdict, and the eval harness
```

## Tests

```bash
python -m unittest discover -s tests -v
```

Covers corpus loading, a CONSENSUS question citing both agreeing sources, two
CONFLICT questions that cite both disagreeing sources and set `needs_review`,
a SINGLE_SOURCE question, an out-of-scope question refused as INSUFFICIENT,
and a regression guard that the bundled eval stays at verdict accuracy =
citation coverage = conflict recall = 1.0.

## Notes

- All corpus data is fictional; no client data is included.
- Conflict detection, citations, refusal, and evaluation are the point — swap
  the LLM or the vector store freely behind the same interfaces.
- Claim extraction is intentionally simple (regex over numbers + units) so the
  offline path stays dependency-free; a production version would extend it
  with unit conversion (e.g. weeks ↔ days) or an LLM-based claim normalizer
  behind the same interface.

## License

MIT
