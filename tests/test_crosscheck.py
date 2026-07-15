"""Offline tests for corpus loading, cross-document conflict detection, and
the evaluation harness.

No network or API key needed (uses the lexical retriever).
Run:  python -m unittest discover -s tests
"""
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag.chunk import load_corpus  # noqa: E402
from rag.crosscheck import crosscheck  # noqa: E402
from rag.evaluate import run_eval, summarize  # noqa: E402
from rag.retrieve import LexicalRetriever  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS = os.path.join(ROOT, "corpus")
EVALSET = os.path.join(ROOT, "eval_set.json")


class TestCrossCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chunks = load_corpus(CORPUS)
        cls.r = LexicalRetriever().fit(cls.chunks)

    def test_corpus_loaded(self):
        self.assertGreaterEqual(len(self.chunks), 15)
        self.assertTrue(all(c.id and c.source and c.text for c in self.chunks))
        sources = {c.source for c in self.chunks}
        self.assertEqual(sources, {
            "pto_policy_2023", "pto_policy_2024",
            "handbook_us", "handbook_eu", "benefits_overview",
        })

    def test_consensus_question_detected_with_two_sources(self):
        res = crosscheck("How many PTO days do full-time employees accrue annually?", self.r)
        self.assertEqual(res.verdict, "CONSENSUS")
        self.assertGreaterEqual(len(res.claims), 2)
        cited = {c["source"] for c in res.claims}
        self.assertIn("pto_policy_2023", cited)
        self.assertIn("pto_policy_2024", cited)

    def test_conflict_question_detected_and_cites_both_sources(self):
        res = crosscheck("How many unused PTO days can I carry over into the next year?", self.r)
        self.assertEqual(res.verdict, "CONFLICT")
        self.assertTrue(res.needs_review)
        cited = {c["source"] for c in res.claims}
        self.assertIn("pto_policy_2023", cited)
        self.assertIn("pto_policy_2024", cited)
        values = {c["value"] for c in res.claims}
        self.assertGreaterEqual(len(values), 2)

    def test_second_conflict_question_across_regional_handbooks(self):
        res = crosscheck("How long is the probationary period for new hires?", self.r)
        self.assertEqual(res.verdict, "CONFLICT")
        self.assertTrue(res.needs_review)
        cited = {c["source"] for c in res.claims}
        self.assertIn("handbook_us", cited)
        self.assertIn("handbook_eu", cited)

    def test_single_source_question(self):
        res = crosscheck("What is the annual wellness stipend?", self.r)
        self.assertEqual(res.verdict, "SINGLE_SOURCE")
        self.assertEqual(len(res.claims), 1)
        self.assertEqual(res.claims[0]["source"], "benefits_overview")

    def test_out_of_scope_question_is_insufficient(self):
        res = crosscheck("What is the office Wi-Fi password?", self.r)
        self.assertEqual(res.verdict, "INSUFFICIENT")
        self.assertEqual(res.claims, [])
        self.assertFalse(res.needs_review)

    def test_eval_harness_scores_perfect_offline(self):
        with open(EVALSET) as f:
            items = json.load(f)
        rows = run_eval(self.r, items, k=8)
        s = summarize(rows)
        self.assertEqual(s["verdict_accuracy"], 1.0)
        self.assertEqual(s["citation_coverage"], 1.0)
        self.assertEqual(s["conflict_recall"], 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
