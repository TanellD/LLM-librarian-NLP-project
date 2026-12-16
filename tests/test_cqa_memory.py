"""Only frozen arrays and toy vectors. No dependence on PyTorch or inference."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import cqa_memory as m


class PublishedComparisonTest(unittest.TestCase):
    def test_cache_allows_one_earlier_key_and_masks_future(self):
        data = dict(earlier=[2, 4, 6], probes=[3, 5, 7],
                    sim=[[.7, .99, .9], [.8, .8, .99], [.5, .7, .98]])
        hit, score = m.nearest_available(data, np.array([[2, 1], [1, 0]]))
        np.testing.assert_array_equal(hit, [[-1, 1, 2], [0, 1, 1]])
        self.assertEqual(score[0, 0], -np.inf)
        self.assertEqual(score[1, 0], .7)

    def test_update_matches_vector_arithmetic(self):
        doc, q = np.eye(2)
        v = np.array([doc, q, q, -q, (doc+q)/np.sqrt(2.)])
        g = v @ v.T
        scores = m.expansion_weights(g, 1, [2, 3, 4])
        self.assertEqual(set(scores), {2, 4})
        expected = np.array([1/np.sqrt(2.), np.sin(np.pi/8)])
        np.testing.assert_allclose([scores[2], scores[4]],
                                   expected * np.exp(expected) / np.exp(expected).sum())
        coeff = m.updated_key(g, [scores], (0,), False)
        target = doc + v[2] + v[4]
        np.testing.assert_allclose(coeff @ v, target / np.linalg.norm(target))
        self.assertIsNone(m.updated_key(g, [{}], (0,), False))
        self.assertEqual(m.expansion_weights(g, 1, []), {})

    def test_two_best_units_after_aggregation(self):
        gains = [{3: .3, 4: .6}, {3: .4, 5: .5}]
        coeff = m.updated_key(np.eye(6), gains, (0, 1), False)
        np.testing.assert_array_equal(np.flatnonzero(coeff), [0, 3, 4])
        np.testing.assert_allclose(np.linalg.norm(coeff), 1)

    def test_updated_document_requires_an_eligible_write(self):
        # One selection belongs to the future, and one history omits the earlier key.
        data = dict(earlier=[5, 25, 20], probes=[10, 30, 35], raw=[[1], [1], [2]],
                    cosine=[[0.], [0.], [.2]])
        block = dict(doc=1, keys=[0, 1], spans=[[3], [4]], rows=[0, 1],
                     products=[[0., 1., 0., 1., 0.]]*2)
        vectors = np.eye(3)[[0, 1, 2, 1, 2]]
        block["gram"] = (vectors @ vectors.T).tolist()
        changes = m.index_updates(data, np.array([[0, 1], [1, 2]]), [block], [1, 1, None])
        for method in [0, 1]:
            edits = changes[method, 0]
            self.assertEqual(len(edits), 1)
            self.assertEqual(list(edits[0][0]), [0])
            self.assertAlmostEqual(edits[0][2], 1 / np.sqrt(2))
            self.assertEqual(len(changes[method, 1]), 2)
            self.assertFalse(changes[method, 2])

    def test_threshold_is_chosen_outside_the_held_out_forum(self):
        n = len(m.FIXED)
        cube = np.zeros((2, 8, n + 3*len(m.CUTS)))
        cube[:, 1:, n+4] = 1.
        cube[:, 1:, n+7] = 1.
        cube[0, 0, n+1] = 1000.
        cube[1, 0, n+4] = 2.
        cube[:, :, n+2*len(m.CUTS)+4] = 17.
        scores, cuts = m.select(cube)
        self.assertEqual(list(cuts[:, 0, 0]), [4, 4])
        # The test score itself varies. All tied candidates prefer the strictest threshold.
        self.assertEqual(list(scores[:, 0, n]), [0., 2.])
        self.assertEqual(list(scores[:, 0, n+2]), [17., 17.])
        self.assertFalse(cuts[:, :, 1].any())

    def test_replay_and_interval_conventions(self):
        result = m.report([m.forum(d, m.OUT/"inputs") for d in m.DOMAINS])
        self.assertEqual(result, m.read(m.OUT/"summary.json"))
        self.assertEqual(set(result["primary"]), {"proximity", "erm"})
        for arm, experiment in result["primary"].items():
            self.assertEqual(experiment["level"], 97.5)
            self.assertAlmostEqual(experiment["delta"],
                                   result["means"]["librarian"] - result["means"][arm], places=5)
