import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from score_history20 import TASKS, TARGET, OUT, read, fuse
from history_controls import run


class HistoryTests(unittest.TestCase):
    def test_pool_constraint(self):
        self.assertEqual(fuse([1,2,3],[7,3]),[3,1,2])
        self.assertEqual(fuse([1,2,3],[]),[1,2,3])

    def test_prefix(self):
        for d in TASKS:
            rows = read(TARGET/(d+".json"))["rows"]
            for p,r in zip(read(OUT/(d+".json")),rows,strict=True):
                self.assertEqual(p[:3],r["candidates"])
                self.assertEqual(len(set(p)),20)
                self.assertEqual(len(p),20)

    def test_same_baseline(self):
        controls = run()["macro"]
        result = read(OUT/"summary.json")
        self.assertAlmostEqual(controls["rewrite"]["score"],result["three_diver_original"]["macro"]["base"])
        self.assertAlmostEqual(controls["exact_cache"]["recurring"],controls["always_fuse"]["recurring"])
        self.assertEqual(result["short_bm25"]["macro"]["checks3"]["listed"],131)
