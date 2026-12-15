import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from index_memory import DEST, ROOT, SOURCE, read, load, Index, evolve, feedback, np
from index_repeats import consensus
from librarian.evaluation import ndcg


class KeyTests(unittest.TestCase):
    def test_multiple_updates(self):
        v = np.eye(3)
        p = np.array([[1.,0,0]])
        np.testing.assert_allclose(evolve(v,p,None,2,[0,1],"mean"),[.5/np.sqrt(1.5)])
        np.testing.assert_allclose(evolve(v,p,None,2,[0,1],"multi"),[1])
        np.testing.assert_allclose(evolve(v,p,[[1]],2,[0],"erm_batch"),[0])

    def test_erm_positive_gain(self):
        vectors = np.array([[1.,0],[1.,0],[0,1]])
        s = np.array([[1.,1.,0.]])
        np.testing.assert_allclose(evolve(vectors@vectors.T,s,[[1]],2,[0],"erm_batch"),[1/np.sqrt(2)])

    def test_base_replay_and_no_future_updates(self):
        for d,(block,h,_) in load(SOURCE).items():
            rows = block["queries"]
            record = read(DEST/f"e5-{d}.json")
            idx = Index(record,rows)
            np.testing.assert_allclose(idx.base[0],[ndcg(p,r["positive"]) for p,r in zip(record["rankings"],rows)])
            future = [None if i in h[0] else r["resolved"] for i,r in enumerate(rows)]
            np.testing.assert_array_equal(idx.apply(h[0],future,"mean",None),idx.base)
            self.assertEqual(feedback(rows,"p100",42),[r["resolved"] for r in rows])

    def test_exclusion_and_new_candidate(self):
        record = dict(keys=["k","l"],spans=[[],[]],touched=[500],rankings=[list(range(101))]*2,
                      values=[list(np.linspace(.7,.2,101))]*2,excluded=[[500],[]],
                      gram=np.eye(3).tolist(),similarities=[[1,0,0]]*2)
        rows = [dict(key=k,positive=[500]) for k in record["keys"]]
        idx = Index(record,rows)
        np.testing.assert_array_equal(idx.base,0)
        np.testing.assert_array_equal(idx.apply([0],[500,None],"multi",None),[[0,100],[0,100]])

    def test_transfer_and_consensus(self):
        old = read(ROOT/"results/reserved-e5-v1/summary.json")
        current = read(DEST/"transfer.json")
        for k in ("full","body"):
            self.assertAlmostEqual(current[k]["macro"]["restricted"]["score"],old[k]["minilm"]["score"])
        self.assertEqual(consensus(2,4,2),2)
        self.assertIsNone(consensus(2,4,6))
        for r in read(DEST/"repeats.json").values():
            self.assertEqual(r["persistent"],r["single"])
