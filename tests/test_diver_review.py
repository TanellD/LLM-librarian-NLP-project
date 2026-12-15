import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from diver_review import policies, evaluate, np
from review_transfer import features,transfer


class HistoricalReview(unittest.TestCase):
    def test_transfer_excludes_held_labels(self):
        pools = [list(range(20))]*8
        logits = np.array([list(range(20,0,-1))]*8)
        x = features(pools,logits,[[2]]*8)
        labels = np.zeros((8,20))
        labels[:,0] = 1
        records = {"other":(x,labels,pools),"held":(x,labels,pools)}
        expected = transfer(records,"held")
        records["held"] = (x,None,pools)
        self.assertEqual(transfer(records,"held"),expected)
        self.assertEqual(expected["learned_60"],[0]*8)

    def test_cutoffs_and_order(self):
        candidates = [list(range(20)) for _ in range(4)]
        scores = np.full((4,20),-2.)
        scores[0,1] = 0
        scores[1,8] = 4
        scores[2,:2] = [3,3]
        scores[3,:2] = [5,3]
        result = policies(candidates,scores)
        self.assertEqual(result["top20_0"],[None,8,0,0])
        self.assertEqual(result["top20_4"],[None,None,None,0])
        self.assertEqual(result["three"],[None,None,0,0])
        self.assertEqual(result["margin"],[None,8,None,0])
        self.assertEqual(result["agree"],[None,None,0,0])

    def test_attribution_and_no_insertion(self):
        rows = [dict(pool=[0,1],gold=[1]),dict(pool=[2,1],gold=[2])]
        known = np.array([[True,False],[False,True]])
        choices = np.array([[0,0],[-1,1]])
        base,stats = evaluate(rows,choices,known,{"top20_0":[1,99]})
        r = stats["top20_0"]
        self.assertEqual(r["ranks"]["missing"]["n"],1)
        self.assertEqual(r["ranks"]["2-10"]["listed"],1)
        self.assertGreater(r["components"]["listed"],0)
        self.assertLess(r["components"]["mismatch"],0)
        self.assertAlmostEqual(r["gain"],0)
        self.assertAlmostEqual(r["score"],base.mean())
        self.assertAlmostEqual(r["changed_pct"],50)
