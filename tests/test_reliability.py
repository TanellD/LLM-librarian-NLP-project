import sys
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from score_reliability import DOMAINS, DIVER, read, inputs, decide, evaluate, mean


class ReliabilityTests(unittest.TestCase):
    def test_gate(self):
        for value in (None,1,99):
            self.assertIsNone(decide([1,2],value,{},True))
        for a,b in ((0,0),(-2,-1),(2,1),(1,1)):
            self.assertIsNone(decide([1,2],2,{1:a,2:b},True))
        self.assertEqual(decide([1,2],2,{1:-1,2:0.1},True),2)

    def test_frozen_history(self):
        ref = read(DIVER/"summary.json")
        for dev,systems in [(True,{"diver":ref["recurring"]["majority"],
                                  "group":ref["grouprank"]["majority"]}),
                            (False,{"e5":read(ROOT/"results/reserved-e5-v1/summary.json")["full"]["minilm"]})]:
            data = [inputs(d,dev) for d in DOMAINS]
            for name,expected in systems.items():
                base,gain,changed,_ = zip(*(evaluate(d,name,"accepted") for d in data))
                self.assertAlmostEqual(mean(base),expected["base" if dev else "raw"])
                self.assertAlmostEqual(mean(gain),expected["gain"])
                for d,x in zip(data,changed):
                    verified = evaluate(d,name,"verified")[2]
                    self.assertTrue(np.all(verified<=x))
