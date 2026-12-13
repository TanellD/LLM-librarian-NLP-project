import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from score_sequence import (DOMAINS, TRACKS, choose, group_scores, interleave,
                            load_domain, mean, read, run_case)


class SequenceTests(unittest.TestCase):
    def test_alternating_and_duplicates(self):
        self.assertEqual(interleave([1,2,3,4,5,6],[1,4,2,7,8,9]),[1,2,4,3,7,5])

    def test_veto_and_abstention(self):
        pool = [0,1,2]
        mini = {0:1,1:3,2:2}
        scores = {0:4,1:4,2:5}
        self.assertEqual(choose(pool,[1,2],mini,"mini"),1)
        self.assertIsNone(choose(pool,[1,2],mini,"veto",scores))
        self.assertEqual(choose(pool,[1,2],mini,"group",scores),2)
        self.assertIsNone(choose(pool,[1,2],mini,"selective_group",scores))
        self.assertIsNone(choose(pool,[1,2],mini,"selective_mini"))
        mini[0] = 0
        self.assertEqual(choose(pool,[1,2],mini,"selective_group",scores),2)
        self.assertIsNone(choose(pool,[],mini,"group",scores))

    def test_replay_and_bounds(self):
        earlier = read(ROOT/"results/reliability-v1/summary.json")
        for split,names in TRACKS.items():
            key = "development" if split=="development" else "transfer"
            blocks = [load_domain(d,split) for d in DOMAINS]
            for name in names:
                parts = [run_case(b,name,"single",3,"mini")[0] for b in blocks]
                self.assertAlmostEqual(mean(parts),earlier[key][name]["reselect"]["gain"])
                for b in blocks:
                    ceiling = run_case(b,name,"mixed",6,"oracle")[0]
                    raw = run_case(b,name,"mixed",6,"mini")
                    gated = run_case(b,name,"mixed",6,"selective_mini")
                    control = run_case(b,name,"mixed",6,"mini",True)
                    self.assertTrue((raw[0]<=ceiling+1e-9).all())
                    self.assertTrue((gated[1]<=raw[1]).all())
                    self.assertTrue((raw[3]==control[3]).all())

    def test_group_order(self):
        scores = group_scores()
        for d in DOMAINS:
            rows = load_domain(d,"development",False)[0]
            for row in rows:
                values = [scores[row["key"]][x] for x in row["group"]]
                self.assertEqual(values,sorted(values,reverse=True))
