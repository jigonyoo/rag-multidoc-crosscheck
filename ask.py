#!/usr/bin/env python3
"""Ask a question across every document in the corpus and see where they agree.

    python ask.py "How many unused PTO days can I carry over?"
    python ask.py "What is the wellness stipend?" --mode llm   # embeddings (needs key)

Offline mode (default) needs no API key. It retrieves across the whole corpus,
shows each source's claim with its citation, and flags CONSENSUS vs CONFLICT
instead of silently returning one source's answer.
"""
from __future__ import annotations

import argparse
import os

from rag.chunk import load_corpus
from rag.crosscheck import MIN_SCORE, crosscheck
from rag.retrieve import EmbeddingRetriever, LexicalRetriever

ROOT = os.path.dirname(os.path.abspath(__file__))


def main(argv=None):
    p = argparse.ArgumentParser(description="Cross-document Q&A with conflict detection")
    p.add_argument("question", nargs="+", help="the question to ask")
    p.add_argument("--mode", choices=["offline", "llm"], default="offline")
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--min-score", type=float, default=MIN_SCORE)
    p.add_argument("--corpus", default=os.path.join(ROOT, "corpus"))
    args = p.parse_args(argv)
    query = " ".join(args.question)

    chunks = load_corpus(args.corpus)
    retriever = (EmbeddingRetriever() if args.mode == "llm" else LexicalRetriever()).fit(chunks)
    res = crosscheck(query, retriever, k=args.k, min_score=args.min_score)

    print(f"\nQ: {query}\n")

    if res.verdict == "INSUFFICIENT":
        print("I don't have enough information in the provided documents to "
              "answer that.")
        print(f"(refused — no confident source; top score {res.top_score:.3f} "
              f"< threshold {args.min_score:.3f})")
        return 0

    print(f"Verdict: {res.verdict}\n")
    for claim in res.claims:
        print(f"  {claim['citation']} {claim['value']:<12} — {claim['sentence']}")

    if res.verdict == "CONFLICT":
        print("\n⚠ CONFLICT — sources disagree, needs human review")
    elif res.needs_review:
        print("\n⚠ low confidence — flagged for human review")

    print("\nRetrieved (top {}):".format(args.k))
    for cid, score in res.retrieved:
        print(f"  {score:.3f}  {cid}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
