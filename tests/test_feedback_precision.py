import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from feedback_precision import endpoints,effects,crossing,read,OUT,np,GRID


class FeedbackPrecision(unittest.TestCase):
    def test_uncovered_and_matched(self):
        rows = [dict(pool=[1,2],gold=[2]),dict(pool=[3,4],gold=[5])]
        good,bad,rate = endpoints(rows,[[8,2],[9,4]])
        self.assertEqual((good,bad,rate),([2,None],[8,9],.5))
        changes = effects(rows,good,np.array([[0,0],[-1,1]]),np.array([60.,0.]))
        np.testing.assert_array_equal(changes,[[40.,0.],[0.,0.]])

    def test_curves(self):
        self.assertIsNone(crossing(-2,-1))
        self.assertEqual(crossing(-1,3),.25)
        result = read(OUT)
        self.assertEqual(result["short"]["covered"],654)
        for r in result.values():
            for gate in ("default","strict"):
                for label in ("base","fusion"):
                    c = r[gate][label]
                    for p in GRID:
                        x = c[str(p)]
                        self.assertAlmostEqual(x["score"],r[label]+x["gain"])
                        self.assertAlmostEqual(x["gain"],(x["repeat"]+x["new"])/2)
                        self.assertAlmostEqual(x["vs_fusion"],x["score"]-r["fusion"])
                    self.assertAlmostEqual(c["50"]["gain"],(c["0"]["gain"]+c["100"]["gain"])/2)
