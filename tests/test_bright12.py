"""Independent replay using direct history means instead of question contributions."""
import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from score_bright12 import TASKS,TARGET,read,auto_select,abbreviate


class Bright12Tests(unittest.TestCase):
    def test_historical_acceptance(self):
        self.assertIsNone(auto_select([0,1,2],[-2,0,-3]))
        self.assertEqual(auto_select([3,0,1],[-1,1,.3]),0)
        self.assertEqual(abbreviate("one two three four five"),"one two three")
        self.assertEqual(len(abbreviate("word "*100).split()),24)

    def test_direct_history_means(self):
        summary = read(TARGET/"summary.json")
        self.assertEqual(set(summary["tasks"]),set(TASKS))
        weights = 1/np.log2(np.arange(2,12))
        for index,d in enumerate(TASKS):
            data = read(TARGET/(d+".json"))
            rows = data["rows"]
            n = len(rows)
            sims = np.array(data["similarities"])
            rng = np.random.default_rng(20261213+index)
            base = np.zeros(n)
            updates = np.zeros((2,n,n))
            for i,r in enumerate(rows):
                gold = set(r["gold"])
                ideal = weights[:len(gold)].sum()
                first = r["pool"][:10]
                def score(order):
                    return 100*sum(w for w,x in zip(weights,order) if x in gold)/ideal
                base[i] = score(first)
                for j,h in enumerate(rows):
                    best = max(zip(h["logits"],h["candidates"]),key=lambda x:x[0])
                    decisions = [best[1] if best[0]>0 else None,
                                 next((x for x in h["candidates"] if x in h["gold"]),None)]
                    for a,x in enumerate(decisions):
                        if x in r["pool"]:
                            updates[a,i,j] = score([x]+[p for p in first if p!=x])-base[i]
            totals = []
            for _ in range(100):
                idx = rng.permutation(n)[:n//2]
                active = np.isin(np.arange(n),idx)
                sims_now = sims[:,idx]
                ranks = np.argsort(-sims_now,axis=1)
                gap = np.sort(sims_now,axis=1)[:,-1]-np.sort(sims_now,axis=1)[:,-2]
                diff = updates[:,np.arange(n),idx[ranks[:,0]]]*(gap>=.03)
                matrix = np.vstack((base,base+diff))
                totals.append((matrix[:,active].mean(axis=1)+matrix[:,~active].mean(axis=1))/2)
            ref = summary["tasks"][d]
            np.testing.assert_allclose(np.mean(totals,axis=0),
                [ref["base"],ref["automatic"]["score"],ref["checks"]["score"]],atol=1e-8,rtol=0)
