import sys
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from score_interventions import rerank, replace_order, read, embedding, DOMAINS, mean


class InterventionTests(unittest.TestCase):
    def test_augmented_sort(self):
        pool = list(range(100))
        scores = {i:-i for i in range(7)}
        scores.update({101:-1.5,102:-12})
        order = rerank(pool,[101,102],scores)
        self.assertEqual(order[:9],[0,1,101,2,3,4,5,6,102])
        self.assertEqual(order[9:],pool[7:98])

    def test_sparse_index_matches_rebuild(self):
        rng = np.random.default_rng(77)
        original = rng.normal(size=300)
        order = np.argsort(-original)[:120]
        stored = (order.tolist(),original[order].tolist())
        for ids in (order[:20],np.arange(20),np.arange(270,290)):
            fresh = original.copy()
            fresh[ids] = rng.normal(size=20)
            self.assertEqual(replace_order(stored,dict(zip(ids,fresh[ids]))),
                             np.argsort(-fresh,kind="stable")[:100].tolist())

    def test_baselines(self):
        old = read(ROOT/"results/reserved-e5-v1/summary.json")
        for track in ("full","body"):
            base = [embedding(d,track,2)["base"][0] for d in DOMAINS]
            self.assertAlmostEqual(mean(base),old[track]["minilm"]["raw"])
