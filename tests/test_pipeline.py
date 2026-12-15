import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from pipeline import compare, metrics, variants
from pipeline_extract import extract


class TestPipeline(unittest.TestCase):
    def test_hit_vs_recall(self):
        self.assertEqual(metrics([1,2,3,4,5],[2,3,6,7])[1:], [0,100,25,50])

    def test_variants(self):
        rows = [{"pool":[1,2,3]}]
        choices = np.array([[-1],[0],[1],[2],[3],[3]])
        self.assertEqual(list(variants(rows,choices,[1,4,None,2])),
                         [(0,-1,[1,2,3]),(0,3,[2,1,3])])

    def test_extraction(self):
        self.assertEqual(extract("blue",["Red. Green.","Blue sea."]), "blue sea")
        self.assertEqual(extract("blue",["Blue sky.","Blue sea."]), "blue sky")

    def test_order_and_duplicates(self):
        self.assertEqual(compare("Blue sky","sky BLUE."),[100,50])
        self.assertEqual(compare("a a","a b"),[50,50])
        self.assertEqual(compare("", "b"),[0,0])
