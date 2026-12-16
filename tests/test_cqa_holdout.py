"""Checks for the prespecified four-forum experiment. NumPy only."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import cqa_holdout as h


class HeldOutTest(unittest.TestCase):
    def test_joint_noninferiority_is_strict_and_not_an_average(self):
        limits = {"proximity": 1., "erm": .9, "mean": -.1}
        self.assertEqual(h.decisions(limits, 2.), dict(H1=False, H2=True, both=False))
        limits["mean"] = -.0999999
        self.assertEqual(h.decisions(limits, 0.), dict(H1=True, H2=False, both=False))
        self.assertTrue(h.decisions(limits, .001)["both"])
        with self.assertRaises(ValueError):
            h.decisions({"proximity": 1., "erm": 1.}, .1)
        with self.assertRaises(ValueError):
            h.decisions(limits, np.nan)

    def test_splits_and_seeds(self):
        self.assertEqual(h.HELD_OUT, ("english", "gaming", "physics", "stats"))
        self.assertFalse(set(h.HELD_OUT) & set(h.study.mem.DOMAINS))
        self.assertEqual(h.CUTOFF, .93)
        self.assertEqual(h.TOLERANCE, .1)
        for j, d in enumerate(h.HELD_OUT):
            _, _, hist, _, _ = h.study.inputs(d, root=h.OUT / "inputs")
            rng = np.random.default_rng(20261221+j)
            expected = [rng.permutation(h.SIZE[d])[:h.SIZE[d]//2] for _ in range(100)]
            np.testing.assert_array_equal(hist, expected)

    def test_model_digests_match_development(self):
        # Compare model identities only. No development scores enter the analysis.
        meta = h.study.mem.read(h.study.mem.OUT / "inputs/android.json")["manifest"]
        mini = h.study.mem.read(h.study.OUT / "inputs/android.json")
        for d in h.HELD_OUT:
            memory = h.study.mem.read(h.OUT / "inputs/memory" / f"{d}.json")
            tokens = h.study.mem.read(h.OUT / "inputs/tokens" / f"{d}.json")
            self.assertEqual(memory["manifest"], meta)
            for k in ("mini_model", "mini_tokenizer"):
                self.assertEqual(tokens[k], mini[k])

    def test_replay(self):
        result = h.evaluate(h.OUT / "inputs")
        self.assertEqual(result, h.study.mem.read(h.OUT / "summary.json"))
        self.assertEqual(result["archive"]["probes"], 584)
        self.assertEqual(result["eligibility"]["gaming"]["historical_pairs"], 160*20-9)
        self.assertEqual(sum(r["short_historical_lists"] for r in result["eligibility"].values()), 6)
        self.assertEqual(sum(r["short_current_lists"] for r in result["eligibility"].values()), 1)
        self.assertEqual(result["paired"]["no_margin_skip_vs_no_margin"]["rerank_saved_pct"],
                         result["arms"]["no_margin_skip"]["saved_pct"])
