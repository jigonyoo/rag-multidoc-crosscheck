"""Evaluation harness — proves the conflict detector actually detects conflicts.

A cross-check pipeline is only a trust layer if its verdicts are right. This
harness scores `crosscheck()` against a labelled question set on:

* verdict accuracy   - does the predicted verdict (INSUFFICIENT / SINGLE_SOURCE /
  CONSENSUS / CONFLICT) match the expected one?
* citation coverage  - for non-INSUFFICIENT questions, do the cited sources
  include every source the question is expected to draw on? (Missing a source
  in a CONFLICT means a human reviewer would not see both sides.)
* conflict recall    - of the questions that should trigger CONFLICT, how many
  actually did? A conflict detector that misses conflicts is worse than one
  that over-flags, so this is reported on its own.

Run:  python -m rag.evaluate            (offline lexical retriever)
      python -m rag.evaluate --mode llm (uses embeddings; needs key)
"""
from __future__ import annotations

import argparse
import json
import os

from .crosscheck import MIN_SCORE, crosscheck
from .chunk import load_corpus
from .retrieve import EmbeddingRetriever, LexicalRetriever

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def run_eval(retriever, eval_items, k=8, min_score=MIN_SCORE):
    rows = []
    for item in eval_items:
        res = crosscheck(item["question"], retriever, k=k, min_score=min_score)
        got_sources = [c["source"] for c in res.claims]
        expected_sources = item.get("expected_sources", [])

        verdict_ok = res.verdict == item["expected_verdict"]
        if res.verdict == "INSUFFICIENT":
            citation_ok = True  # nothing to cite; refusal is the correct behavior
        else:
            citation_ok = all(s in got_sources for s in expected_sources)

        rows.append({
            "question": item["question"],
            "expected_verdict": item["expected_verdict"],
            "got_verdict": res.verdict,
            "verdict_ok": verdict_ok,
            "citation_ok": citation_ok,
            "needs_review": res.needs_review,
            "top_score": res.top_score,
            "got_sources": got_sources,
        })
    return rows


def summarize(rows):
    n = len(rows)
    verdict_accuracy = sum(r["verdict_ok"] for r in rows) / max(n, 1)

    citable = [r for r in rows if r["expected_verdict"] != "INSUFFICIENT"]
    citation_coverage = sum(r["citation_ok"] for r in citable) / max(len(citable), 1)

    conflicts = [r for r in rows if r["expected_verdict"] == "CONFLICT"]
    conflict_recall = (sum(r["got_verdict"] == "CONFLICT" for r in conflicts) /
                       max(len(conflicts), 1))

    return {
        "n": n,
        "conflicts": len(conflicts),
        "verdict_accuracy": round(verdict_accuracy, 3),
        "citation_coverage": round(citation_coverage, 3),
        "conflict_recall": round(conflict_recall, 3),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description="Evaluate the cross-document conflict detector")
    p.add_argument("--mode", choices=["offline", "llm"], default="offline")
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--corpus", default=os.path.join(ROOT, "corpus"))
    p.add_argument("--eval", default=os.path.join(ROOT, "eval_set.json"))
    args = p.parse_args(argv)

    chunks = load_corpus(args.corpus)
    retriever = (EmbeddingRetriever() if args.mode == "llm" else LexicalRetriever()).fit(chunks)
    with open(args.eval) as f:
        items = json.load(f)

    rows = run_eval(retriever, items, k=args.k)
    print(f"{'VERDICT':<20}{'OK':>5}  QUESTION")
    print("-" * 78)
    for r in rows:
        tag = r["got_verdict"] if r["verdict_ok"] else f"{r['got_verdict']}!={r['expected_verdict']}"
        ok = "y" if r["verdict_ok"] and r["citation_ok"] else "n"
        print(f"{tag:<20}{ok:>5}  {r['question']}")

    s = summarize(rows)
    print("\nSummary:")
    print(f"  verdict accuracy : {s['verdict_accuracy']}  ({s['n']} questions)")
    print(f"  citation coverage: {s['citation_coverage']}  (non-refused questions)")
    print(f"  conflict recall  : {s['conflict_recall']}  ({s['conflicts']} labelled CONFLICT questions)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
