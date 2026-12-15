import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from experience import aggregate, apply, events, reviews


class ExperienceTests(unittest.TestCase):
    def test_majority(self):
        v = np.array([[1,1,2,0],[3,4,3,4],[0,0,0,0],[2,0,0,0]])
        win,strong = aggregate(v)
        self.assertEqual(win.tolist(),[1,3,0,2])
        self.assertEqual(strong.tolist(),[1,0,0,0])

    def test_exclusions_and_injection(self):
        base = list(range(100))
        raw = base[::-1]
        self.assertEqual(apply("promote",base,raw,[],111,[]),base)
        self.assertEqual(apply("inject",base,raw,[],111,[]),[111]+base[:-1])
        self.assertEqual(apply("route",base,raw,[],111,[111]),base)
        self.assertEqual(apply("route",base,raw,[],111,[]),[111]+raw[:-1])
        self.assertEqual(apply("cache",base,raw,[111,112],None,[111]),[112]+raw[:-1])

    def test_weights(self):
        known = np.array([[1,0,0],[0,1,0]],bool)
        choices = np.array([[0,0,-1],[1,1,-1]])
        edges = list(events(known,choices))
        np.testing.assert_allclose(sum(w for _,_,w in edges),[1,1])
        np.testing.assert_allclose(next(w for i,j,w in edges if i==0 and j==1),[0,.25])

    def test_noise(self):
        gold = np.zeros((1000,20),bool)
        gold[:500,4] = True
        v = reviews(gold,.8,1.,0.,42)
        self.assertAlmostEqual((v>0).mean(),.5,delta=.01)
        self.assertAlmostEqual((v==5).sum()/(v>0).sum(),.8,delta=.01)
        dup = reviews(gold,.8,1.,1.,42)
        self.assertTrue((dup==v[:,:,:1]).all())
        oracle = reviews(gold,1.,1.,0.,42)
        self.assertTrue((oracle[:,:500]==5).all() and (oracle[:,500:]==0).all())
