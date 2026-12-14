import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from dense_history import DEST, read, OUT, np
from diver_skip import policy, run


class DenseHistoryTests(unittest.TestCase):
    def test_threshold_uses_only_dev(self):
        dev = np.array([True,True,False,False])
        threshold,accepted = policy(np.array([.1,.3,.01,.95]),dev)
        self.assertAlmostEqual(threshold,.2)
        np.testing.assert_array_equal(accepted,[False,True])

    def test_full_question_alignment(self):
        stats = read(DEST/"summary.json")
        baseline = read(OUT/"summary.json")["three_diver_original"]["macro"]
        self.assertAlmostEqual(stats["all"]["macro"]["diver_full"]["semantic"]["score"],
                               baseline["fusion20"]["score"])
        for key in ("e5_full","bge_full","e5_short","bge_short","diver_full"):
            self.assertEqual(stats["all"]["macro"][key]["hits"],sum(
                stats[x]["macro"][key]["hits"] for x in ("reserved","reworded")))

    def test_exact_control(self):
        summary = read(DEST/"summary.json")["reserved"]["macro"]
        skip = run()["macro"]
        self.assertAlmostEqual(skip["baseline"]["score"],summary["baseline"])
        self.assertAlmostEqual(skip["fuse_on_repeat"]["score"],summary["diver_full"]["identity"]["score"])
        self.assertTrue(0<skip["skip_pct"]<50)
