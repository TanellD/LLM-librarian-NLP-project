import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from score_flash_diver import source_effects,indices,np,ndcg


class SourceEffects(unittest.TestCase):
    def test_single_match_attribution(self):
        rows = [dict(pool=[1,2],gold=[2]),dict(pool=[1,2],gold=[1])]
        known = np.array([[True,False],[False,True]])
        choices = np.array([[0,0],[-1,1]])
        gain = 100-ndcg([1,2],[2])
        full = source_effects(rows,choices,known,[2,None],[0,1])
        np.testing.assert_allclose(full,[[gain,-gain],[0,0]])
        np.testing.assert_allclose(source_effects(rows,choices,known,[2],[0]),full[:1])

    def test_sampling_is_independent_of_row_order(self):
        keys = [str(i) for i in range(100)]
        def selected(seq):
            return {seq[i] for i in indices("biology",seq)}
        self.assertEqual(len(selected(keys)),10)
        self.assertEqual(selected(keys),selected(keys[::-1]))
