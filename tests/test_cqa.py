import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from cqa_replay import match_prior, OUT, DOMAINS, read


class HistoryTest(unittest.TestCase):
    def test_newer_and_single_keys(self):
        data = dict(earlier=[1,3,5,7],probes=[2,4,6,8],
                    sim=[[.7,.9,.95,1]]*4,exact=[[3],[0],[1],[2]])
        known,best,near,exact = match_prior(data,np.array([[0,1,2],[0,1,3]]))
        self.assertEqual(best[0,0],-1)
        self.assertEqual(near[1,0],-1)
        self.assertEqual(best[0,1],1)
        self.assertEqual(best[0,2],-1)
        self.assertEqual(near[0,2],2)
        self.assertEqual(exact[1,3],-1)
        self.assertTrue(known[0,2])
        self.assertFalse(known[1,2])

    def test_temporal_and_candidate_exclusions(self):
        total = 0
        for d in DOMAINS:
            data = read(OUT/f"{d}.json")
            sources = set(data["earlier"])
            total += len(sources)
            for q,k,raw,old,g in zip(*(data[key] for key in
                    ("probes","earlier","raw","old","gold")),strict=True):
                self.assertLess(k,q)
                self.assertLess(max(old),k)
                self.assertLess(max(raw+g),q)
                self.assertTrue(sources.isdisjoint(old+raw+g))
                self.assertLess(min(g),k)
        self.assertEqual(total,914)
