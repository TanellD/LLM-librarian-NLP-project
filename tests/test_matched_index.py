import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from matched_index import setup, read, DEST, ROOT, DOMAINS, np
from ten_keys import merged, closest_merge


class MatchedInputs(unittest.TestCase):
    def test_closest_merge(self):
        pool = list(range(10))
        values = [.95,.85]+[.2]*8
        history = [list(range(10,20)),[1]+list(range(20,29))]
        scores = np.array([.6,.8])
        self.assertEqual(closest_merge(pool,values,history,scores,set()),
                         merged(pool,values,history,scores,set()))
        for scores,blocked in ((np.array([.8,.8]),set()),(scores,{21})):
            with self.assertRaises(AssertionError):
                closest_merge(pool,values,history,scores,blocked)

    def test_equal_evidence(self):
        history = [list(range(12,22)),list(range(22,32))]
        current = list(range(10))
        self.assertEqual(merged(current,[.2]*10,history,[.7,-np.inf],set()),history[0])
        self.assertEqual(merged(current,[.9]*10,history,[.7,.3],set()),current)
        self.assertNotIn(12,merged(current,[.2]*10,history,[.7,-np.inf],{12}))
        self.assertEqual(merged(current,[.2]*10,history,[-np.inf,-np.inf],set()),current)

    def test_same_questions_and_feedback(self):
        for d in DOMAINS:
            seen = set()
            for split in ("development","evaluation"):
                a,h,known,c,p,selections,weights = setup("e5",d,split)
                b,h2,_,c2,p2,selections2,weights2 = setup("bge",d,split)
                keys = {r["key"] for r in a.rows}
                self.assertFalse(keys&seen)
                seen.update(keys)
                self.assertEqual(a.rows,b.rows)
                self.assertEqual(selections,selections2)
                self.assertEqual(weights,weights2)
                np.testing.assert_array_equal(h,h2)
                np.testing.assert_array_equal(c,c2)
                np.testing.assert_array_equal(p,p2)
                self.assertTrue(np.all((c<0)|(c[:,:,None]==h[:,None,:]).any(axis=2)))
                self.assertTrue(np.all((p<0)|(p[:,:,None]==h[:,None,:]).any(axis=2)))
                for picks in selections.values():
                    self.assertTrue(all(x is None or x in a.ids and x in b.ids for x in picks))
                self.assertTrue(all(w in (.25,.5,.75,1) for w in weights))
            self.assertEqual(len(seen),len(read(ROOT/f"results/bright12-v1/{d}.json")["rows"]))

    def test_weights_and_identity(self):
        idx,h,_,c,_,picks,_ = setup("e5","biology","development")
        js = picks["diver"]
        np.testing.assert_allclose(idx.apply(h[0],js,"mean",c[0]),
                                   idx.apply(h[0],js,"weighted",c[0],[1.]*len(js)))
        np.testing.assert_allclose(idx.apply(h[0],js,"weighted",c[0],[0.]*len(js)),idx.base)

    def test_prior_baseline(self):
        records = read(DEST/"summary.json")
        previous = read(ROOT/"results/index-memory-v1/summary.json")
        for name in ("bge","e5"):
            a,b = (records[name+"_"+s]["macro"] for s in ("development","evaluation"))
            self.assertEqual((a["n"],b["n"]),(77,230))
            self.assertAlmostEqual(a["baseline"],previous[name]["macro"]["base"])
        self.assertAlmostEqual(records["e5_evaluation"]["macro"]["baseline"],
                               read(ROOT/"results/index-memory-v1/transfer.json")["full"]["macro"]["base"])
