import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from score_outside import candidates, insert, opportunity, recall, choose
from outside_agreement import shortlist


class OutsideTests(unittest.TestCase):
    def test_agreement_respects_incoming_exclusions(self):
        rec = dict(excluded=[1],dense=[1,2,4],sparse=[1,2,4])
        self.assertEqual(shortlist(rec,[2],[1,2,3,4]),(4,3))
        self.assertEqual(shortlist(rec,[2],[1,2,3]),(None,3))

    def test_fixed_budget(self):
        self.assertEqual(insert([1,2,3],4),[4,1,2])
        self.assertEqual(insert([1,2,3],3),[3,1,2])
        self.assertEqual(insert([1,2,3],None),[1,2,3])
        self.assertAlmostEqual(recall(insert([1,2,3],4),{3,4}),50)

    def test_alternatives(self):
        pool = [0,1,2]
        x = candidates(pool,[4,0,1,7,8],{8},[9,10,11])
        self.assertEqual(x,dict(inside=[1],outside=[4,7],combined=[4,1,7],current=[9,10]))
        self.assertIsNone(choose(pool,x["outside"],{0:6,4:6,7:3},"mini"))
        self.assertEqual(choose(pool,x["outside"],{0:6,4:7,7:3},"mini"),4)

    def test_complete_and_partial_misses(self):
        rows = [dict(key=str(i),positive=gold,mixed=[3,4],pool=[1,2])
                for i,gold in enumerate(([1,3],[4],[5]))]
        info = {r["key"]:dict(excluded=[],dense=[5],sparse=[]) for r in rows}
        stats = opportunity(rows,"pool",info)
        self.assertEqual(stats["complete_miss"],2)
        self.assertEqual(stats["mixed6"],dict(issues=2,rescues=1,positives=2))
        self.assertEqual(stats["each100"]["rescues"],1)
