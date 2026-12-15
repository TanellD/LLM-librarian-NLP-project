from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from discovery import lists, select, effect


class DiscoveryTests(unittest.TestCase):
    def test_no_future_votes(self):
        s = dict(short=[9],static=list(range(20)),gold={3},
                 trials=[[(3,1.),(4,-1.)],[],[(3,2.)]]+[[]]*7)
        catalog = {name:(seq,support) for name,seq,support in lists(s)}
        def choice(k):
            name = f"varied{k}"
            return dict(select(name,*catalog[name],s,set()))
        self.assertEqual(choice(1)["mini"],3)
        self.assertIsNone(choice(1)["repeat"])
        self.assertIsNone(choice(2)["repeat"])
        self.assertEqual(choice(3)["repeat"],3)
        self.assertIsNone(dict(select("varied3",*catalog["varied3"],s,{3}))["oracle"])

    def test_recovery_and_displacement(self):
        pool = list(range(100))
        self.assertEqual(effect(pool,{100},100)[2:5].tolist(),[100,0,100])
        self.assertEqual(effect(pool,{99},100)[2:5].tolist(),[0,100,-100])
        self.assertEqual(effect(pool,{99,100},100)[2:5].tolist(),[0,0,0])
        self.assertFalse(effect(pool,{99},None).any())
