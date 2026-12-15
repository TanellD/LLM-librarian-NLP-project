import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from score_pro_pilot import pick


class ProPolicies(unittest.TestCase):
    def test_escalation(self):
        self.assertEqual(pick("abstain",0,5),(5,True))
        self.assertEqual(pick("abstain",2,5),(2,False))
        self.assertEqual(pick("below_three",3,4),(3,False))
        self.assertEqual(pick("below_three",4,0),(0,True))
        self.assertEqual(pick("confirm",2,2),(2,True))
        self.assertEqual(pick("confirm",0,3),(0,False))
        self.assertEqual(pick("confirm",1,3),(0,True))

    def test_single_reviewer_controls(self):
        self.assertEqual(pick("flash",1,2),(1,False))
        self.assertEqual(pick("pro",1,2),(2,True))
        with self.assertRaises(ValueError):
            pick("unknown",1,2)
