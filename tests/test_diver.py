import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from diver_group import parse, permutation, plan
from score_diver import bypass, evaluate, read, SOURCE


class DiverTests(unittest.TestCase):
    def test_ranking(self):
        groups = [(list(range(i,i+10)), [j for j in range(10)]) for i in range(0,100,10)]
        order = permutation(groups+groups)
        self.assertEqual(order[:4],[9,19,29,39])
        self.assertEqual(sorted(order),list(range(100)))

    def test_invalid_group(self):
        self.assertIsNone(parse("no answer"))
        self.assertIsNone(parse('{"[1]":2}'))
        valid = json.dumps({"["+str(i+1)+"]":i for i in range(10)})
        self.assertEqual(parse("<answer>"+valid+"</answer>"),list(range(10)))

    def test_pilot(self):
        keys = list(read(SOURCE/"workload.json")["earlier_requests"])
        self.assertEqual(plan(keys),plan(keys[::-1]))
        self.assertEqual(len(plan(keys)[0]),6)

    def test_identity(self):
        original = read(SOURCE/"replay.json")
        rankings = {d:{q["key"]:q["nvidia"] for q in b["queries"]} for d,b in original.items()}
        x = evaluate(rankings)
        routed = bypass(rankings, rankings, {k:20 for group in rankings.values() for k in group})
        self.assertAlmostEqual(routed["keep"]["gain"],0)
        self.assertAlmostEqual(routed["requests_pct"],routed["tokens_pct"])
        self.assertAlmostEqual(routed["promote"]["gain"],x["majority"]["route"]["promotion_delta"])
        for row in x.values():
            self.assertEqual(row["difference_vs_nv_gain"],0)
        self.assertAlmostEqual(x["majority"]["score"],52.127758,places=6)
        self.assertAlmostEqual(x["resolved"]["score"],60.058694,places=6)
