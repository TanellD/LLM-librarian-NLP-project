import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from review_controls import subsets, decide, distribution, np


class ReviewControlsTests(unittest.TestCase):
    def test_subsets(self):
        anchored = subsets(5,True)
        self.assertEqual(anchored.shape,(126,5))
        self.assertTrue((anchored[:,0]==0).all())
        self.assertFalse((subsets(5,False)==0).any())
        self.assertEqual(len(set(map(tuple,anchored))),126)
        self.assertEqual(subsets(10,True).tolist(),[list(range(10))])
        with self.assertRaises(ValueError):
            subsets(10,False)

    def test_retention(self):
        votes = np.array([[0,1,1],[7,0,0],[4,5,0],[9,9,2],[8,7,7]])
        p,a = decide(votes)
        self.assertEqual(p.tolist(),[1,7,4,9,7])
        self.assertEqual(a.tolist(),[0,7,0,9,0])

    def test_mass(self):
        p = distribution(np.array([[1,0],[2,0],[1,20]]))
        np.testing.assert_allclose(p.sum(1),1)
        self.assertAlmostEqual(p[0,1],2/3)
        self.assertAlmostEqual(p[1,0],2/3)
