import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from diver_v3_worker import combine, group_scores, pilot, scale, np


class TestDiverV3(unittest.TestCase):
    def test_selection(self):
        self.assertEqual(pilot(list(map(str,range(103)))),["28","67","24","46","95","100"])

    def test_group(self):
        d = {f"[{i}]":i%11 for i in range(1,21)}
        self.assertEqual(group_scores("preface <answer>"+json.dumps(d)+"</answer>"),
                         [i%11/10 for i in range(1,21)])
        del d["[5]"]
        with self.assertRaises(ValueError):
            group_scores(json.dumps(d))

    def test_fusion(self):
        order = combine([.2,.2,.2],[0,1,.5],[0,.5,1])
        self.assertEqual(order["point"],[1,2,0])
        self.assertEqual(order["group"],[2,1,0])
        self.assertEqual(order["joint"],[1,2,0])
        np.testing.assert_allclose(scale(np.array([1.,1.])),[0,0])
