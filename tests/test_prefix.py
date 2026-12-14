import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from score_prefix import prefix_lookup, np, read, DEST, OUT, TASKS
from score_reworded import run


class PrefixTests(unittest.TestCase):
    def test_ambiguous_abstention(self):
        hist = np.array([[0,1],[0,2]])
        np.testing.assert_array_equal(prefix_lookup([0,0,2],hist),[[-1,-1,-1],[0,0,2]])

    def test_compare_same_histories(self):
        control = read(OUT/"summary.json")["short_bm25"]["tasks"]
        result = read(DEST/"bm25.json")["tasks"]
        for d in TASKS:
            self.assertAlmostEqual(control[d]["fusion20"]["gain"],result[d]["e5"]["gain"])
            self.assertEqual(read(DEST/(d+".json"))["exact_hits"],0)

    def test_rewording(self):
        stats = run()["macro"]
        self.assertEqual(stats["n"],77)
        self.assertEqual(stats["exact"]["gain"],0)
        self.assertEqual(stats["identity"]["false_pct"],0)
        self.assertEqual(stats["identity"]["correct_pct"],100)
