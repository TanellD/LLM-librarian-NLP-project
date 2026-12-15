import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from promotion_value import actions, predict, training_keys, np, FEATURES


class PromotionValue(unittest.TestCase):
    def test_only_other_tasks_supply_targets(self):
        x = np.ones((2,3,len(FEATURES)))
        y = np.ones((2,3,3))
        records = {"theoremqa_theorems":(x,None),"theoremqa_questions":(x,None),
                   "biology":(x,y)}
        self.assertEqual(training_keys(records,"theoremqa_questions"),["biology"])
        np.testing.assert_allclose(predict(records,"theoremqa_theorems"),y)

    def test_controls_and_eligibility(self):
        x = np.ones((1,4,len(FEATURES)))
        x[0,3] = 0
        x[0,:,1] = [.03,.06,.05,.10]
        pred = np.array([[[1,0,0],[-2,1,.1],[0,-1,1],[100,100,100]]])
        rules = actions(x,pred)
        np.testing.assert_array_equal(rules["strict"],[[0,1,0,0]])
        np.testing.assert_array_equal(rules["adaptive"],[[1,2,0,0]])
        np.testing.assert_array_equal(rules["positive"],[[1,0,0,0]])
        np.testing.assert_array_equal(rules["relevance"],[[0,0,1,0]])
        self.assertAlmostEqual(rules["random"].sum(),1.)
        for a in rules.values():
            self.assertEqual(a[0,3],0)
