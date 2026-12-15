from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from bypass_validate import OUT, TASKS, read, prepare, route, np, contributions


class TestValidation(unittest.TestCase):
    def test_pre_reranking_gate(self):
        raw = list(range(100))
        self.assertTrue(route(raw,True,9,10).local)
        self.assertEqual(route(raw,True,9,10).ranking[:2],(9,0))
        self.assertFalse(route(raw,True,10,10).local)
        self.assertFalse(route(raw,False,0,10).local)
        self.assertFalse(route(raw,True,None,10).local)

    def test_eligibility_before_scores(self):
        pools = read(OUT/"candidates.json")
        self.assertEqual(len(pools),230)
        for d,count in zip(TASKS[:3],(59,59,52),strict=True):
            rows,known,choices,selected = prepare(d,pools)
            skip = np.array([[route(row["pool"],j>=0,selected[j] if j>=0 else None,10).local
                              for row,j in zip(rows,col,strict=True)] for col in choices])
            self.assertEqual(skip.any(0).sum(),count)
            self.assertTrue((choices<0).any())
            self.assertFalse(skip[choices<0].any())
            self.assertAlmostEqual(contributions(skip,known,.5).mean(),
                (contributions(skip,known,0.).mean()+contributions(skip,known,1.).mean())/2)
