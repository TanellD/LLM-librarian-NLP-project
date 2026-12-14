import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from reuse_gate import DEST, ROOT, SOURCE, TASKS, events, fit, decide, rate_matched, read, np


class ReuseGateTests(unittest.TestCase):
    def test_random_matches_counts_with_empty_histories(self):
        eligible = np.array([[1,1,0],[0,0,0],[1,1,1]],dtype=bool)
        selected = np.array([[1,0,0],[0,0,0],[1,1,0]],dtype=bool)
        p = rate_matched(selected,eligible)
        np.testing.assert_allclose(p.sum(axis=1),selected.sum(axis=1))
        self.assertTrue((p[~eligible]==0).all())

    def test_frozen_model_and_eligibility(self):
        dev = set(read(SOURCE/"workload.json")["earlier_requests"])
        train = [events(d,"bge","train",dev) for d in TASKS[:3]]
        self.assertEqual(sum(len(t[3]) for t in train),77)
        model = fit(train)
        saved = read(DEST/"summary.json")["results"]["bge"]["model"]
        for k in model:
            np.testing.assert_allclose(saved[k],model[k],atol=1e-8)
        x,_,_,_ = events("biology","bge","test",dev)
        self.assertFalse(decide(x,model)[x[:,:,5]==0].any())

    def test_alignment_and_oracle(self):
        previous = read(ROOT/"results/dense-history-v1/summary.json")["reserved"]["macro"]
        reports = read(DEST/"summary.json")["results"]
        for method,report in reports.items():
            m = report["macro"]
            self.assertGreaterEqual(m["positive_only"]["gain"],m["learned"]["gain"])
            if method=="transfer":
                self.assertEqual(m["n"],1077)
                continue
            self.assertEqual(m["n"],230)
            arm = method+("_full" if method=="diver" else "_short")
            self.assertAlmostEqual(previous[arm]["semantic"]["score"],m["fuse"]["score"])
