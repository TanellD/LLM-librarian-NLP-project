from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from librarian.dataset import load
from librarian.evaluation import contributions, ndcg
from librarian.feedback import majority, review
from librarian.memory import match, promote
from librarian.study import replay


class ReplayTests(unittest.TestCase):
    def test_history_membership(self):
        data = load(ROOT / "datasets/recurring-bright")
        self.assertEqual(sum(mask.sum() for _, _, mask in data.values()), 3800)
        for block, hist, mask in data.values():
            self.assertTrue((mask.any(axis=0) & ~mask.all(axis=0)).all())
            self.assertEqual(len(block["queries"]), mask.shape[1])
            self.assertEqual(hist.shape[0], 100)

    def test_no_fallback(self):
        block = {"queries": [{"nvidia": [0, 1], "positive": [1]}]}
        raw, scores = replay(block, np.array([[0], [-1]]), [[]])
        np.testing.assert_allclose(scores[:, 0], raw[0])

    def test_outside_pool_is_explicit(self):
        block = {"queries": [{"nvidia": [2, 3], "positive": [0]}]}
        args = block, np.array([[0]]), [[(0, 1)]]
        self.assertEqual(replay(*args)[1][0, 0], 0)
        self.assertEqual(replay(*args, allow_insert=True)[1][0, 0], 100)

    def test_gate(self):
        np.testing.assert_array_equal(match([[.5, .51], [.7, .5]], [[1, 0]]), [[-1, 0]])
        with self.assertRaises(ValueError):
            match([[1]], [[0]])

    def test_promotion(self):
        self.assertEqual(promote([2, 3, 0], 0), [0, 2, 3])
        self.assertEqual(promote([2, 3], 0), [2, 3])

    def test_errors_and_stopping(self):
        row = {"generated": [0, 1, 2], "positive": [1]}
        self.assertEqual(review(row), ([(1, 1)], 2))
        events, cost = review(row, false_accept=.5, false_reject=.2)
        self.assertAlmostEqual(sum(x[1] for x in events), .95)
        self.assertAlmostEqual(cost, 1.6)
        self.assertEqual(review(row, false_accept=1), ([(0, 1)], 1))

    def test_panel(self):
        row = {"generated": [0, 1], "votes": [["direct", "context", "no"],
                                                ["direct", "direct", "context"]]}
        self.assertEqual(majority(row), 1)

    def test_scoring(self):
        self.assertEqual(ndcg([1, 2], [1, 2]), 100)
        self.assertEqual(ndcg([2, 1], [1], k=1), 0)
        known = np.array([[True, False, False]])
        self.assertAlmostEqual(contributions(np.array([100, 0, 0]), known, .5).mean(), 50)
