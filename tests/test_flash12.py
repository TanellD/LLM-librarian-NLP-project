import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from score_bright12 import read,TARGET,replay_task
from score_flash12 import evaluate,OUTPUT


class FlashReviewTests(unittest.TestCase):
    def test_illegal_decision(self):
        data = read(TARGET/"biology.json")
        illegal = [None]*len(data["rows"])
        illegal[0] = -1
        with self.assertRaises(ValueError):
            replay_task("biology",data,{"flash":illegal})

    def test_flash_only(self):
        votes = read(OUTPUT/"votes.json")["votes"]
        self.assertEqual(len(votes),1384)
        self.assertTrue(all(type(i)==int and 0<=i<=3 for i in votes.values()))
        summary = evaluate(votes)
        earlier = read(TARGET/"summary.json")
        for task,r in summary["tasks"].items():
            self.assertAlmostEqual(r["base"],earlier["tasks"][task]["base"])
            self.assertAlmostEqual(r["automatic"]["gain"],earlier["tasks"][task]["automatic"]["gain"])
            self.assertLessEqual(r["flash"]["listed"],r["checks"]["accepted"])
