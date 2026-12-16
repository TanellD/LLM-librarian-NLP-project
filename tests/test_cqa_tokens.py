"""No corpus, model weights or network required."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import cqa_tokens as t


class TokenComparisonTest(unittest.TestCase):
    def test_rerank_only_charges_ten_and_preserves_ties(self):
        docs = list(range(15))
        scores = {k: (k % 2, k+1) for k in docs}
        order, tokens = t.rerank(docs, scores)
        self.assertEqual(order, docs[1:10:2]+docs[:10:2]+docs[10:])
        self.assertEqual(tokens, 55)

    def test_skip_uses_raw_eligibility_and_keeps_the_same_promotion(self):
        raw = list(range(20))
        base = raw[::-1]
        ranked = sorted(base[:10]) + base[10:]
        self.assertIsNone(t.promote_pair(raw, base, ranked, 10, [10]))
        self.assertIsNone(t.promote_pair(raw, base, ranked, None, [10]))
        self.assertEqual(t.promote_pair(raw, base, ranked, 9, [9]), (100., 100.))
        first, second = t.promote_pair(raw, base, ranked, 9, [10])
        self.assertGreater(first, second)
        self.assertEqual(second, 0.)

    def test_preparation_counts_stored_entries_even_when_reviewer_abstains(self):
        hist = np.array([[0], [1], [1]])
        records = [dict(mini=10, key=2, flan=[[4, 2], [5, 1]], expansion=[5]),
                   dict(mini=40, key=5, flan=[], expansion=[])]
        work = t.preparation(hist, records, [7, None])
        self.assertEqual(work["mini"], 15)
        self.assertEqual(work["prompt"], 1.5)
        self.assertEqual(work["output"], .5)
        self.assertEqual(work["entries"], .5)
        self.assertEqual(work["key"], 2)

    def test_costs_separate_the_tokenizers_and_reuse_reviews(self):
        prep = dict(mini=2, key=3, expansion=4, current=5, prompt=6, output=7)
        rates = (1, 2, 3, 4)
        work = t.volume("erm", 1, prep)
        self.assertAlmostEqual(t.price(work, rates), (3+24+18+28)/1000)
        self.assertAlmostEqual(t.price(work, rates, reuse_reviews=True), (1+24+18+28)/1000)
        for method, expected in [("fusion", 11), ("proximity", 17), ("reviewed_cache", 19),
                                 ("mean", 19), ("librarian_skip", 19)]:
            self.assertAlmostEqual(t.price(t.volume(method, 1, prep), rates), expected/1000)
        for rate in (-1., np.inf, np.nan):
            with self.assertRaises(ValueError):
                t.price(work, [rate, 1., 1., 1.])

    def test_full_paired_replay(self):
        report = t.report(t.OUT / "inputs")
        self.assertEqual(report, t.mem.read(t.OUT / "summary.json"))
        rows = report["arms"]
        self.assertEqual(set(rows), set(t.ARMS))
        for k in t.RULES:
            self.assertEqual(rows[k]["saved_pct"]["value"], 0)
            self.assertEqual(rows[k+"_skip"]["per_1000"]["mini_review"], rows[k]["per_1000"]["mini_review"])
            self.assertEqual(rows[k+"_skip"]["saved_pct"], report["paired"][k+"_skip_vs_"+k]["rerank_saved_pct"])
        self.assertLessEqual(rows["librarian_skip"]["skipped_pct"], rows["no_margin_skip"]["skipped_pct"])
