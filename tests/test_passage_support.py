import sys
import unittest
from pathlib import Path
from math import log

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from passage_support import combine,promote,TEMP


class PassageSupport(unittest.TestCase):
    def test_only_active_history_contributes(self):
        lists = [[(5,1,0),(7,2,1)],[(5,1,0),(8,2,0)],[(99,1,0)]]
        sims = [.8,.8,1.]
        best = combine(lists,[0,1],sims,True)
        total = combine(lists,[0,1],sims,True,True)
        self.assertNotIn(99,total)
        self.assertAlmostEqual(best[5],.8)
        self.assertAlmostEqual(total[5],.8+TEMP*log(2))
        self.assertAlmostEqual(total[7],.8-1.5*TEMP)
        self.assertEqual(best[8],total[8])
        self.assertGreater(total[8],total[7])

    def test_merge_preserves_higher_scores(self):
        current = {3:.8,4:.7}
        self.assertEqual(promote(current,{3:.6,11:.75}),[3,11,4])
        self.assertEqual(current,{3:.8,4:.7})
