import unittest
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from diver_paired import rank, recurring


class PairedTests(unittest.TestCase):
    def test_margin(self):
        pool = [2,0,1]
        self.assertEqual(rank(pool,[.7,.69,None]),pool)
        self.assertEqual(rank(pool,[.7,.6,None]),[0,2,1])
        self.assertEqual(rank(pool,[.7,None,None]),pool)
        self.assertEqual(rank(pool,[None]*3,True),pool)
        self.assertEqual(sorted(rank(pool,[.7,.6,None],True)),[0,1,2])

    def test_matched_replay(self):
        report = recurring()
        self.assertEqual(report["encoder"]["better"],9)
        self.assertEqual(report["group"]["worse"],9)
